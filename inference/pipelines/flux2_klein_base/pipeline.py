from typing import Any, Callable

import numpy as np
import PIL
import torch
from diffusers.pipelines.flux2.pipeline_output import Flux2PipelineOutput

from . import attend as attend_ops
from . import conform as conform_ops
from .cfg import XLA_AVAILABLE, Flux2KleinPipeline, compute_empirical_mu, retrieve_timesteps
from .guidance import METHODS, Term, combine, flow_step, role_latents, routed_step
from .guidance import apg as apg_ops
from .guidance import cfg as cfg_ops
from .guidance import cfg0s as cfg0s_ops
from .guidance import cfgpp as cfgpp_ops
from .guidance import oseg as oseg_ops
from .guidance import pag as pag_ops
from .guidance import sag as sag_ops
from .guidance import seg as seg_ops
from .guidance import tcfg as tcfg_ops

if XLA_AVAILABLE:
    import torch_xla.core.xla_model as xm


class Flux2KleinComposablePipeline(Flux2KleinPipeline):
    def _predict(
        self,
        latent,
        timestep,
        embeds,
        text_ids,
        latent_ids,
        image_latents,
        image_latent_ids,
        cache_name,
        attention_kwargs,
    ):
        model_input = latent.to(self.transformer.dtype)
        image_ids = latent_ids
        if image_latents is not None:
            model_input = torch.cat([latent, image_latents], dim=1).to(
                self.transformer.dtype
            )
            image_ids = torch.cat([latent_ids, image_latent_ids], dim=1)
        time = timestep.expand(latent.shape[0]).to(latent.dtype)
        with self.transformer.cache_context(cache_name):
            value = self.transformer(
                hidden_states=model_input,
                timestep=time / 1000,
                guidance=None,
                encoder_hidden_states=embeds,
                txt_ids=text_ids,
                img_ids=image_ids,
                joint_attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]
        return value[:, : latent.size(1)]

    def _attend(
        self,
        latent,
        step,
        timestep,
        tokens,
        map_size,
        prompt_embeds,
        text_ids,
        latent_ids,
        image_latents,
        image_latent_ids,
        attention_kwargs,
        max_refinement,
    ):
        def probe_fn(work):
            def call():
                self._predict(
                    work,
                    timestep,
                    prompt_embeds,
                    text_ids,
                    latent_ids,
                    image_latents,
                    image_latent_ids,
                    "attend",
                    attention_kwargs,
                )

            return attend_ops.probe(
                self.transformer, tokens.token_positions, latent.shape[1], call
            )

        return attend_ops.attend_step(
            latent,
            step,
            tokens,
            map_size[0],
            map_size[1],
            probe_fn,
            max_refinement=max_refinement,
        )

    def _hybrid(
        self,
        latent,
        step,
        timestep,
        tokens,
        semantic,
        map_size,
        prompt_embeds,
        text_ids,
        latent_ids,
        image_latents,
        image_latent_ids,
        attention_kwargs,
        objective,
        conform_weight,
        previous,
        max_refinement,
    ):
        def probe_fn(work):
            def call():
                self._predict(
                    work,
                    timestep,
                    prompt_embeds,
                    text_ids,
                    latent_ids,
                    image_latents,
                    image_latent_ids,
                    "attend",
                    attention_kwargs,
                )

            return attend_ops.probe(
                self.transformer, tokens.token_positions, latent.shape[1], call
            )

        return conform_ops.hybrid_step(
            latent,
            step,
            tokens,
            semantic,
            map_size[0],
            map_size[1],
            probe_fn,
            objective,
            conform_weight=conform_weight,
            previous=previous,
            max_refinement=max_refinement,
        )

    def __call__(
        self,
        image: list[PIL.Image.Image] | PIL.Image.Image | None = None,
        prompt: str | list[str] = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 30,
        sigmas: list[float] | None = None,
        guidance_scale: float = 7,
        method: str = "cfg",
        attend: str = "off",
        attention_objective: str = "attend",
        conform_weight: float = 1,
        subjects: list[str] | None = None,
        token_groups: list[list[str]] | None = None,
        negative_prompt: str | list[str] = "",
        use_cfgpp: bool = True,
        use_cfg_zero_star: bool = True,
        use_zero_init: bool = True,
        zero_steps: int = 2,
        use_apg: bool = True,
        apg_eta: float = 0,
        apg_step_radius: float = 0,
        apg_momentum: float = -0.5,
        use_tcfg: bool = True,
        tcfg_rank: int = 1,
        pag_scale: float = 1.5,
        pag_applied_layers: list[str] | None = None,
        sag_scale: float = 0.4,
        sag_blur_sigma: float = 3,
        sag_mask_threshold: float = 1,
        sag_applied_layers: list[str] | None = None,
        seg_scale: float = 2,
        oseg_scale: float = 0.75,
        seg_blur_sigma: float = 10,
        seg_applied_layers: list[str] | None = None,
        attend_max_refinement: int = 20,
        num_images_per_prompt: int = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        callback_on_step_end: Callable[[int, int, dict], None] | None = None,
        callback_on_step_end_tensor_inputs: list[str] = ["latents"],
        max_sequence_length: int = 512,
        text_encoder_out_layers: tuple[int] = (9, 18, 27),
    ):
        if method not in METHODS:
            raise ValueError(f"unknown guidance method {method!r}")
        if attend not in {"off", "latent", "positive", "negative"}:
            raise ValueError(f"unknown Attend-and-Excite mode {attend!r}")
        if method == "no_cfg" and attend not in {"off", "latent"}:
            raise ValueError("no_cfg supports only attend=off and attend=latent")
        objectives = {"attend", *conform_ops.OBJECTIVES}
        if attention_objective not in objectives:
            raise ValueError(f"unknown attention objective {attention_objective!r}")
        if attention_objective != "attend":
            if method != "apg" or attend != "latent":
                raise ValueError("CONFORM hybrids require method=apg and attend=latent")
            if subjects is not None:
                raise ValueError("CONFORM hybrids use token_groups or automatic groups")
        if attend != "off" and (not isinstance(prompt, str) or num_images_per_prompt != 1):
            raise ValueError("Attend-and-Excite currently requires one prompt and one image")

        self.check_inputs(
            prompt=prompt,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            guidance_scale=guidance_scale,
        )
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False
        self.last_attend_metadata = None

        if isinstance(prompt, str):
            batch_size = 1
        elif isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]
        device = self._execution_device

        with torch.no_grad():
            prompt_embeds, text_ids = self.encode_prompt(
                prompt=prompt,
                prompt_embeds=prompt_embeds,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                text_encoder_out_layers=text_encoder_out_layers,
            )
            need_negative = method != "no_cfg"
            negative_text_ids = None
            if need_negative:
                if isinstance(prompt, list) and isinstance(negative_prompt, str):
                    negative_prompt = [negative_prompt] * len(prompt)
                negative_prompt_embeds, negative_text_ids = self.encode_prompt(
                    prompt=negative_prompt,
                    prompt_embeds=negative_prompt_embeds,
                    device=device,
                    num_images_per_prompt=num_images_per_prompt,
                    max_sequence_length=max_sequence_length,
                    text_encoder_out_layers=text_encoder_out_layers,
                )

            if image is not None and not isinstance(image, list):
                image = [image]
            condition_images = None
            if image is not None:
                condition_images = []
                for source in image:
                    self.image_processor.check_image_input(source)
                    image_width, image_height = source.size
                    if image_width * image_height > 1024 * 1024:
                        source = self.image_processor._resize_to_target_area(
                            source, 1024 * 1024
                        )
                        image_width, image_height = source.size
                    multiple = self.vae_scale_factor * 2
                    image_width = image_width // multiple * multiple
                    image_height = image_height // multiple * multiple
                    condition_images.append(
                        self.image_processor.preprocess(
                            source,
                            height=image_height,
                            width=image_width,
                            resize_mode="crop",
                        )
                    )
                    height = height or image_height
                    width = width or image_width

            height = height or self.default_sample_size * self.vae_scale_factor
            width = width or self.default_sample_size * self.vae_scale_factor
            channels = self.transformer.config.in_channels // 4
            latents, latent_ids = self.prepare_latents(
                batch_size=batch_size * num_images_per_prompt,
                num_latents_channels=channels,
                height=height,
                width=width,
                dtype=prompt_embeds.dtype,
                device=device,
                generator=generator,
                latents=latents,
            )
            image_latents = None
            image_latent_ids = None
            if condition_images is not None:
                image_latents, image_latent_ids = self.prepare_image_latents(
                    images=condition_images,
                    batch_size=batch_size * num_images_per_prompt,
                    generator=generator,
                    device=device,
                    dtype=self.vae.dtype,
                )

        latent_height = 2 * (int(height) // (self.vae_scale_factor * 2))
        latent_width = 2 * (int(width) // (self.vae_scale_factor * 2))
        map_size = (latent_height // 2, latent_width // 2)
        base_attention = dict(attention_kwargs or {})
        method_attention = dict(base_attention)
        if method == "pag":
            method_attention.update(
                guidance_kwargs=dict(
                    pag_image_seq_len=latents.shape[1], pag_text_seq_len=text_ids.shape[1]
                )
            )
        elif method in {"seg", "oseg"}:
            method_attention.update(
                guidance_kwargs=dict(
                    seg_image_height=map_size[0],
                    seg_image_width=map_size[1],
                    seg_image_seq_len=latents.shape[1],
                    seg_text_seq_len=text_ids.shape[1],
                )
            )
        elif method == "sag":
            method_attention.update(
                guidance_kwargs=dict(
                    sag_image_height=map_size[0],
                    sag_image_width=map_size[1],
                    sag_image_seq_len=latents.shape[1],
                    sag_text_seq_len=text_ids.shape[1],
                )
            )

        sigmas = (
            np.linspace(1, 1 / num_inference_steps, num_inference_steps)
            if sigmas is None
            else sigmas
        )
        if getattr(self.scheduler.config, "use_flow_sigmas", False):
            sigmas = None
        mu = compute_empirical_mu(latents.shape[1], num_inference_steps)
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        scheduler_sigmas = self.scheduler.sigmas.to(device=device, dtype=torch.float32)
        warmup = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        tokens = None
        semantic = None
        if attend != "off":
            if attention_objective == "attend":
                found = attend_ops.extract_subjects(prompt, subjects)
            else:
                if token_groups is None:
                    semantic_groups = conform_ops.extract_semantic_groups(prompt)
                else:
                    semantic_groups = conform_ops.manual_semantic_groups(
                        prompt, token_groups
                    )
                found = [group.root for group in semantic_groups]
            if not found:
                raise ValueError("Attend-and-Excite found no NOUN or PROPN subjects")
            tokens = attend_ops.prompt_tokens(
                self.tokenizer, prompt, found, max_length=max_sequence_length
            )
            if attention_objective != "attend":
                semantic = conform_ops.map_semantic_tokens(tokens, semantic_groups)
            self.last_attend_metadata = {
                "mode": attend,
                "objective": attention_objective,
                "subjects": tokens.metadata(),
                "steps": [],
            }
            if token_groups is not None:
                self.last_attend_metadata["manual_token_groups"] = token_groups
            if semantic is not None:
                self.last_attend_metadata["semantic_groups"] = semantic.metadata(tokens)
            self.transformer.requires_grad_(False)
        if method == "apg":
            if self.last_attend_metadata is None:
                self.last_attend_metadata = {
                    "mode": "off",
                    "objective": "none",
                    "steps": [],
                }
            self.last_attend_metadata["apg_steps"] = []

        processors = None
        if method == "pag":
            processors = pag_ops.install(self.transformer, pag_applied_layers)
        elif method == "sag":
            processors = sag_ops.install(self.transformer, sag_applied_layers)
        elif method == "seg":
            processors = seg_ops.install(
                self.transformer, seg_applied_layers, seg_blur_sigma
            )
        elif method == "oseg":
            processors = oseg_ops.install(
                self.transformer, seg_applied_layers, seg_blur_sigma
            )

        self.scheduler.set_begin_index(0)
        momentum_buffer = None
        previous_maps = None
        try:
            with self.progress_bar(total=num_inference_steps) as progress:
                for index, timestep in enumerate(timesteps):
                    if self.interrupt:
                        continue
                    self._current_timestep = timestep
                    delta = torch.zeros_like(latents)
                    step_metadata = None
                    if tokens is not None and tokens.groups and index <= 14:
                        with torch.enable_grad():
                            if attention_objective == "attend":
                                changed, step_metadata = self._attend(
                                    latents,
                                    index,
                                    timestep,
                                    tokens,
                                    map_size,
                                    prompt_embeds,
                                    text_ids,
                                    latent_ids,
                                    image_latents,
                                    image_latent_ids,
                                    base_attention,
                                    attend_max_refinement,
                                )
                            else:
                                changed, step_metadata, previous_maps = self._hybrid(
                                    latents,
                                    index,
                                    timestep,
                                    tokens,
                                    semantic,
                                    map_size,
                                    prompt_embeds,
                                    text_ids,
                                    latent_ids,
                                    image_latents,
                                    image_latent_ids,
                                    base_attention,
                                    attention_objective,
                                    conform_weight,
                                    previous_maps,
                                    attend_max_refinement,
                                )
                        delta = changed - latents
                    roles = role_latents(latents, delta, attend)

                    with torch.no_grad():
                        positive = self._predict(
                            roles["positive"],
                            timestep,
                            prompt_embeds,
                            text_ids,
                            latent_ids,
                            image_latents,
                            image_latent_ids,
                            "cond",
                            base_attention,
                        )
                        if method == "no_cfg":
                            terms = [Term(1, "positive", positive)]
                        else:
                            negative = None
                            if method != "oseg":
                                if method == "sag":
                                    sag_ops.reset(processors.active, record=True)
                                negative = self._predict(
                                    roles["negative"],
                                    timestep,
                                    negative_prompt_embeds,
                                    negative_text_ids,
                                    latent_ids,
                                    image_latents,
                                    image_latent_ids,
                                    "uncond",
                                    method_attention if method == "sag" else base_attention,
                                )
                                if method == "sag":
                                    for processor in processors.active:
                                        processor.do_record = False

                            if method == "cfg":
                                terms = cfg_ops.terms(positive, negative, guidance_scale)
                            elif method == "cfgpp":
                                value = (
                                    cfgpp_ops.scale(
                                        guidance_scale,
                                        scheduler_sigmas[index],
                                        scheduler_sigmas[index + 1],
                                    )
                                    if use_cfgpp
                                    else guidance_scale
                                )
                                terms = cfg_ops.terms(positive, negative, value)
                            elif method == "cfg0s":
                                terms = cfg0s_ops.cfg0s_terms(
                                    positive,
                                    negative,
                                    guidance_scale,
                                    index,
                                    zero_steps,
                                    use_zero_init,
                                    use_cfg_zero_star,
                                )
                            elif method == "tcfg":
                                terms = tcfg_ops.tcfg_terms(
                                    positive,
                                    negative,
                                    guidance_scale,
                                    tcfg_rank,
                                    use_tcfg,
                                )
                            elif method == "pag":
                                for processor in processors.active:
                                    processor.do_perturb = True
                                try:
                                    perturbed = self._predict(
                                        roles["positive"],
                                        timestep,
                                        prompt_embeds,
                                        text_ids,
                                        latent_ids,
                                        image_latents,
                                        image_latent_ids,
                                        "pag",
                                        method_attention,
                                    )
                                finally:
                                    for processor in processors.active:
                                        processor.do_perturb = False
                                terms = pag_ops.terms(
                                    positive,
                                    negative,
                                    perturbed,
                                    guidance_scale,
                                    pag_scale,
                                )
                            elif method == "sag":
                                attention = sag_ops.merge(processors.active)
                                if attention is None:
                                    raise RuntimeError("SAG recorded no attention")
                                degraded = sag_ops.degraded_latent(
                                    self,
                                    roles["negative"],
                                    negative,
                                    attention,
                                    map_size,
                                    scheduler_sigmas[index],
                                    latent_ids,
                                    sag_blur_sigma,
                                    sag_mask_threshold,
                                )
                                degraded_negative = self._predict(
                                    degraded,
                                    timestep,
                                    negative_prompt_embeds,
                                    negative_text_ids,
                                    latent_ids,
                                    image_latents,
                                    image_latent_ids,
                                    "sag",
                                    base_attention,
                                )
                                terms = sag_ops.terms(
                                    positive,
                                    negative,
                                    degraded_negative,
                                    guidance_scale,
                                    sag_scale,
                                )
                            elif method == "seg":
                                for processor in processors.active:
                                    processor.do_perturb = True
                                try:
                                    perturbed_negative = self._predict(
                                        roles["negative"],
                                        timestep,
                                        negative_prompt_embeds,
                                        negative_text_ids,
                                        latent_ids,
                                        image_latents,
                                        image_latent_ids,
                                        "seg",
                                        method_attention,
                                    )
                                finally:
                                    for processor in processors.active:
                                        processor.do_perturb = False
                                terms = seg_ops.terms(
                                    positive,
                                    negative,
                                    perturbed_negative,
                                    guidance_scale,
                                    seg_scale,
                                )
                            elif method == "oseg":
                                for processor in processors.active:
                                    processor.do_perturb = True
                                try:
                                    perturbed_negative = self._predict(
                                        roles["negative"],
                                        timestep,
                                        negative_prompt_embeds,
                                        negative_text_ids,
                                        latent_ids,
                                        image_latents,
                                        image_latent_ids,
                                        "uncond_oseg",
                                        method_attention,
                                    )
                                    perturbed_positive = self._predict(
                                        roles["positive"],
                                        timestep,
                                        prompt_embeds,
                                        text_ids,
                                        latent_ids,
                                        image_latents,
                                        image_latent_ids,
                                        "oseg",
                                        method_attention,
                                    )
                                finally:
                                    for processor in processors.active:
                                        processor.do_perturb = False
                                terms = oseg_ops.terms(
                                    positive,
                                    perturbed_negative,
                                    perturbed_positive,
                                    guidance_scale,
                                    oseg_scale,
                                )
                            elif method == "apg" and use_apg:
                                apg_metadata = {}
                                velocity, momentum_buffer = apg_ops.velocity(
                                    roles["positive"],
                                    roles["negative"],
                                    positive,
                                    negative,
                                    scheduler_sigmas[index],
                                    guidance_scale,
                                    eta=apg_eta,
                                    radius=apg_step_radius,
                                    momentum=apg_momentum,
                                    momentum_buffer=momentum_buffer,
                                    metadata=apg_metadata,
                                )
                                if step_metadata is not None:
                                    step_metadata["apg"] = apg_metadata
                                self.last_attend_metadata["apg_steps"].append(
                                    {"step": index, **apg_metadata}
                                )
                                terms = None
                            elif method == "apg":
                                terms = cfg_ops.terms(
                                    positive, negative, guidance_scale
                                )

                        old_dtype = latents.dtype
                        if method == "apg" and use_apg:
                            if attend in {"off", "latent"}:
                                latents = self.scheduler.step(
                                    velocity,
                                    timestep,
                                    roles["positive"],
                                    return_dict=False,
                                )[0]
                            else:
                                latents = flow_step(
                                    roles["positive"],
                                    velocity,
                                    scheduler_sigmas[index],
                                    scheduler_sigmas[index + 1],
                                )
                        elif attend in {"off", "latent"}:
                            latents = self.scheduler.step(
                                combine(terms),
                                timestep,
                                roles["positive"],
                                return_dict=False,
                            )[0]
                        else:
                            latents = routed_step(
                                terms,
                                roles,
                                scheduler_sigmas[index],
                                scheduler_sigmas[index + 1],
                            )
                        if latents.dtype != old_dtype and torch.backends.mps.is_available():
                            latents = latents.to(old_dtype)

                    if step_metadata is not None:
                        self.last_attend_metadata["steps"].append(step_metadata)

                    if callback_on_step_end is not None:
                        values = {key: locals()[key] for key in callback_on_step_end_tensor_inputs}
                        output = callback_on_step_end(self, index, timestep, values)
                        latents = output.pop("latents", latents)
                        prompt_embeds = output.pop("prompt_embeds", prompt_embeds)
                    if index == len(timesteps) - 1 or (
                        index + 1 > warmup
                        and (index + 1) % self.scheduler.order == 0
                    ):
                        progress.update()
                    if XLA_AVAILABLE:
                        xm.mark_step()
        finally:
            if processors is not None:
                processors.restore()

        self._current_timestep = None
        with torch.no_grad():
            latents = self._unpack_latents_with_ids(
                latents, latent_ids, latent_height // 2, latent_width // 2
            )
            mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(
                latents.device, latents.dtype
            )
            std = torch.sqrt(
                self.vae.bn.running_var.view(1, -1, 1, 1)
                + self.vae.config.batch_norm_eps
            ).to(latents.device, latents.dtype)
            latents = self._unpatchify_latents(latents * std + mean)
            if output_type == "latent":
                result = latents
            else:
                result = self.vae.decode(latents, return_dict=False)[0]
                result = self.image_processor.postprocess(result, output_type=output_type)
        self.maybe_free_model_hooks()
        if not return_dict:
            return (result,)
        return Flux2PipelineOutput(images=result)


Flux2KleinUnifiedPipeline = Flux2KleinComposablePipeline
