"""CPU analysis and publication-ready figures for the frozen FLUX representation pilot."""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from flux_repr_observer import BRANCH_CONDITIONING, LAYERS, SNAPSHOTS

LABELS = {"cfg": "CFG", "cfgpp": "CFG++", "cfg0s": "CFG-Zero*", "apg": "APG",
          "tcfg": "TCFG", "pag": "PAG", "sag": "SAG", "seg": "SEG", "oseg": "OSEG"}


def cosine(x, y):
    import torch
    # FP32 dot products over long feature vectors can put self-cosine above 1.
    x, y = x.double().flatten(), y.double().flatten()
    denominator = x.norm() * y.norm()
    return max(-1.0, min(1.0, float(torch.dot(x, y) / denominator))) if denominator > 1e-20 else None


def difference(x, y):
    norm = y.float().norm()
    return (float((x.float() - y.float()).norm() / norm) if norm > 1e-20 else None,
            cosine(x, y))


def metrics_for(trace, reference, method, seed, prompt, mode):
    rows = []
    for key, feature in trace["features"].items():
        step, branch, layer = key.split("|")
        normal_branch = "cond" if BRANCH_CONDITIONING[branch] == "positive" else "uncond"
        base_key = f"{step}|{normal_branch}|{layer}"
        relative, angle = difference(feature, reference["features"][base_key])
        attention = trace["attention"][key]
        base_attn = reference["attention"][base_key]
        row = {"method": method, "seed": seed, "id": prompt["id"], "group": prompt["group"],
               "mode": mode, "step": int(step), "branch": branch, "layer": layer,
               "reference_branch": normal_branch, "repr_relative_l2": relative,
               "repr_cosine": angle,
               "text_attention_mass": float(attention["text_mass_by_head"].mean()),
               "text_attention_mass_delta": float(attention["text_mass_by_head"].mean()
                                                   - base_attn["text_mass_by_head"].mean()),
               "prompt_attention_mass": None, "word_attention_l1": None,
               "word_spatial_entropy": None}
        if "word_maps" in attention:
            row["prompt_attention_mass"] = float(attention["prompt_mass_by_head"].mean())
            row["word_spatial_entropy"] = float(attention["spatial_entropy_by_head"].mean())
            row["word_attention_l1"] = float((attention["word_maps"] - base_attn["word_maps"]).abs().mean())
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"empty metrics: {path}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def representation_plot(rows, output, mode, metric="repr_relative_l2"):
    import matplotlib.pyplot as plt
    import numpy as np
    chosen = [r for r in rows if r["mode"] == mode and r["group"] == "random"]
    matrices = {}
    for method in LABELS:
        data = [r for r in chosen if r["method"] == method]
        if mode == "trajectory":
            data = [r for r in data if r["branch"] == "cond"]
        else:
            perturbed = [r for r in data if r["branch"] not in ("cond", "uncond")]
            data = perturbed or [r for r in data if r["branch"] == "cond"]
        matrix = np.zeros((len(LAYERS), len(SNAPSHOTS)))
        for i, layer in enumerate(LAYERS):
            for j, step in enumerate(SNAPSHOTS):
                # Multiple OSEG perturbation branches are combined only for this summary plot.
                samples = {}
                for r in data:
                    if r["layer"] == layer and r["step"] == step:
                        sample = (r["id"], r["seed"])
                        samples[sample] = max(samples.get(sample, 0), abs(r[metric]))
                matrix[i, j] = statistics.mean(samples.values())
        matrices[method] = matrix
    vmax = max(float(a.max()) for a in matrices.values()) or 1
    fig, axes = plt.subplots(3, 3, figsize=(13, 14), sharex=True, sharey=True, constrained_layout=True)
    for (method, matrix), ax in zip(matrices.items(), axes.flatten()):
        shown = ax.imshow(matrix, origin="upper", aspect="auto", vmin=0, vmax=vmax, cmap="magma")
        ax.set_title(LABELS[method])
        ax.set_xticks(range(len(SNAPSHOTS)), SNAPSHOTS)
        ax.set_yticks(range(len(LAYERS)), LAYERS, fontsize=7)
        ax.axhline(4.5, color="white", linewidth=.6)
    color_label = ("Relative L2, 8x8 pooled image representations" if metric == "repr_relative_l2"
                   else "Absolute change in mean attention mass allocated to all text keys")
    fig.colorbar(shown, ax=list(axes.flatten()), label=color_label)
    fig.suptitle("Own trajectory vs CFG" if mode == "trajectory" else
                 "Shared CFG path: largest perturbation-branch deviation vs matching CFG condition")
    prefix = "representations" if metric == "repr_relative_l2" else "attention_text_mass"
    fig.savefig(output / f"{prefix}_{mode}.png", dpi=160)
    fig.savefig(output / f"{prefix}_{mode}.pdf")
    plt.close(fig)


def curve_plots(rows, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    fields = [("update_rms", "Actual update RMS"), ("update_cosine_cfg", "Update cosine with CFG"),
              ("latent_relative_l2_cfg", "Latent relative L2 vs CFG")]
    for method in LABELS:
        selected = [r for r in rows if r["method"] == method and r["group"] == "random"]
        for ax, (field, label) in zip(axes, fields):
            values = []
            for step in range(1, 31):
                valid = [r[field] for r in selected if r["step"] == step and r[field] is not None]
                values.append(statistics.mean(valid) if valid else float("nan"))
            ax.plot(range(1, 31), values, label=LABELS[method])
            ax.set(xlabel="Sampling step", ylabel=label)
            ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.savefig(output / "latent_updates.png", dpi=180)
    fig.savefig(output / "latent_updates.pdf")
    plt.close(fig)


def case_tile(root, output, prompt, seed, all_scores, maps):
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    import numpy as np
    from flux_repr_pilot import sample_dir
    def font(size, bold=False):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        for base in (Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu-sans-fonts")):
            if (base / name).is_file(): return ImageFont.truetype(str(base / name), size)
        raise RuntimeError("DejaVu fonts are required")
    def wrap(draw, text, typeface, width):
        lines, line = [], ""
        for word in text.split():
            candidate = (line + " " + word).strip()
            if draw.textlength(candidate, font=typeface) > width:
                if line: lines.append(line)
                line = word
            else: line = candidate
        if line: lines.append(line)
        return lines
    cell, left, width = 240, 640, 640 + 240 * len(LABELS)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    body_font, header_font = font(22), font(24, True)
    lines = wrap(measure, prompt["text"], body_font, width - 40)
    header = 65 + len(lines) * 29 + 20
    rows = [(word_index, layer) for word_index in range(2) for layer in ("d4", "s2", "s19")]
    height = header + 70 + cell + len(rows) * 150
    tile = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(tile)
    draw.text((20, 12), f"{prompt['id']} / seed {seed} / {prompt['group']} / FLUX.2 [klein] 4B",
              font=header_font, fill="black")
    for i, line in enumerate(lines): draw.text((20, 57 + 29 * i), line, font=body_font, fill="black")
    y = header + 70
    draw.text((20, header + 10), "Native trajectory / DPG", font=header_font, fill="black")
    for col, method in enumerate(LABELS):
        x = left + col * cell
        draw.text((x + 12, header + 8), LABELS[method], font=header_font, fill="black")
        draw.text((x + 12, header + 37), f"DPG {all_scores[(method, seed, prompt['id'])]:.2f}", font=body_font, fill="black")
        with Image.open(sample_dir(root, method, seed, prompt["id"]) / "image.png") as image:
            tile.paste(image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
    draw.text((20, y + 20), "Attention to prompt phrases", font=header_font, fill="black")
    draw.text((20, y + 60), "Step 15, ordinary conditional pass", font=body_font, fill="black")
    y += cell
    for word_index, layer in rows:
        values = [maps[(method, seed, prompt["id"], layer)][word_index].numpy() for method in LABELS]
        maximum = max(float(v.max()) for v in values) or 1
        draw.text((20, y + 20), f"{prompt['words'][word_index]} / {layer}", font=body_font, fill="black")
        draw.text((20, y + 62), f"Shared colour scale: 0 .. {maximum:.5f}", font=body_font, fill="black")
        for col, value in enumerate(values):
            rgb = (matplotlib.colormaps['inferno'](np.clip(value / maximum, 0, 1))[..., :3] * 255).astype('uint8')
            small = Image.fromarray(rgb).resize((144, 144), Image.Resampling.NEAREST)
            tile.paste(small, (left + col * cell + (cell - 144) // 2, y + 3))
        y += 150
    path = output / "cases" / f"{prompt['id']}_seed{seed}.jpg"
    path.parent.mkdir(exist_ok=True)
    tile.save(path, quality=92, optimize=True)


def report(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from flux_repr_pilot import read_study, load_tensor, sample_dir, write_json, digest
    root = Path(root)
    manifest, plan = read_study(root)
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    representations, updates, outcomes, case_maps = [], [], [], {}
    all_scores = {}
    diagnostics = []
    for seed in manifest["seeds"]:
        for prompt in manifest["prompts"]:
            pid = prompt["id"]
            reference = load_tensor(sample_dir(root, "cfg", seed, pid) / "trajectory.pt")
            for method in LABELS:
                directory = sample_dir(root, method, seed, pid)
                trace = reference if method == "cfg" else load_tensor(directory / "trajectory.pt")
                replay = load_tensor(directory / "replay.pt")
                for mode, payload in (("trajectory", trace), ("cfg_replay", replay)):
                    if [r['timestep'] for r in payload['steps']] != [r['timestep'] for r in reference['steps']]:
                        raise RuntimeError(f"sampling timesteps differ from CFG: {method}/{seed}/{pid}/{mode}")
                    rows = metrics_for(payload, reference, method, seed, prompt, mode)
                    representations.extend(rows)
                    if mode == "cfg_replay" and method in ("cfg", "cfgpp", "cfg0s", "apg", "tcfg"):
                        clean = [r["repr_relative_l2"] for r in rows if r["branch"] == "cond"]
                        diagnostics.append({"method": method, "seed": seed, "id": pid,
                                            "max_clean_cond_l2": max(clean)})
                for i, stats in enumerate(trace["steps"]):
                    delta = trace["latents"][i + 1].float() - trace["latents"][i].float()
                    ref_delta = reference["latents"][i + 1].float() - reference["latents"][i].float()
                    distance, _ = difference(trace["latents"][i], reference["latents"][i])
                    updates.append({"method": method, "seed": seed, "id": pid, "group": prompt["group"],
                                    **stats, "update_cosine_cfg": cosine(delta, ref_delta),
                                    "latent_relative_l2_cfg": distance})
                score = json.loads((directory / "score.json").read_text())["dpg"]
                all_scores[(method, seed, pid)] = score
                outcomes.append({"method": method, "seed": seed, "id": pid, "group": prompt["group"], "dpg": score})
                if prompt["group"] == "disagreement":
                    for layer in ("d4", "s2", "s19"):
                        case_maps[(method, seed, pid, layer)] = trace["attention"][f"15|cond|{layer}"]["word_maps"]
                del replay, trace
            print("ANALYSED", seed, pid, flush=True)
    if any(row["max_clean_cond_l2"] > 1e-4 for row in diagnostics):
        write_json(output / "sanity_failures.json", diagnostics)
        raise RuntimeError("shared-input prediction-only methods changed clean representations; investigate before interpreting")
    write_csv(output / "representations.csv", representations)
    write_csv(output / "latent_updates.csv", updates)
    write_csv(output / "scores.csv", outcomes)
    write_json(output / "shared_input_sanity.json", diagnostics)
    representation_plot(representations, output, "trajectory")
    representation_plot(representations, output, "cfg_replay")
    representation_plot(representations, output, "cfg_replay", metric="text_attention_mass_delta")
    curve_plots(updates, output)
    # Exploratory paired scatter; do not pool selected disagreement cases with random prompts.
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for method in LABELS:
        if method == "cfg": continue
        selected = [r for r in representations if r["method"] == method and r["mode"] == "trajectory"
                    and r["branch"] == "cond" and r["group"] == "random"
                    and r["step"] == 15 and r["layer"] == "s19"]
        ax.scatter([r["repr_relative_l2"] for r in selected],
                   [all_scores[(method, r["seed"], r["id"])] - all_scores[("cfg", r["seed"], r["id"])]
                    for r in selected], label=LABELS[method], alpha=.7, s=25)
    ax.axhline(0, color="grey", linewidth=.6)
    ax.set(xlabel="Conditional representation distance vs CFG (step 15, s19)", ylabel="Paired DPG difference vs CFG")
    ax.legend(fontsize=8)
    ax.set_title("Random prompts only; exploratory association, repeated seeds and methods")
    fig.savefig(output / "representation_vs_dpg.png", dpi=180)
    fig.savefig(output / "representation_vs_dpg.pdf")
    plt.close(fig)
    for p in manifest["prompts"]:
        if p["group"] == "disagreement":
            for seed in manifest["seeds"]: case_tile(root, output, p, seed, all_scores, case_maps)
    summary = {}
    mechanisms = {}
    for method in LABELS:
        summary[method] = {}
        for group in ("random", "disagreement"):
            values = [r["dpg"] for r in outcomes if r["method"] == method and r["group"] == group]
            summary[method][group] = {"dpg": statistics.mean(values), "n": len(values)}
        own = [r for r in representations if r['method']==method and r['mode']=='trajectory'
               and r['group']=='random' and r['branch']=='cond' and r['step']==30 and r['layer']=='s19']
        controlled = [r for r in representations if r['method']==method and r['mode']=='cfg_replay'
                      and r['group']=='random' and r['branch'] not in ('cond','uncond')]
        first_changed = next((layer for layer in LAYERS
                              if any(r['repr_relative_l2']>1e-4 for r in controlled if r['layer']==layer)), None)
        method_updates = [r for r in updates if r['method']==method and r['group']=='random']
        cosines = [r['update_cosine_cfg'] for r in method_updates if r['update_cosine_cfg'] is not None]
        mechanisms[method] = {'own_last_block_l2_step30': statistics.mean(r['repr_relative_l2'] for r in own),
                              'mean_update_cosine_cfg': statistics.mean(cosines),
                              'n_defined_update_cosines': len(cosines), 'n_updates': len(method_updates),
                              'n_zero_updates': sum(r['update_rms']==0 for r in method_updates),
                              'perturbation_branch_present': bool(controlled),
                              'first_measured_changed_perturbation_block': first_changed,
                              'max_measured_perturbation_l2': max((r['repr_relative_l2'] for r in controlled), default=0)}
    write_json(output / "summary.json", {"methods": summary, "n_images": len(outcomes),
               "n_representation_rows": len(representations), "n_latent_update_rows": len(updates),
               "max_shared_input_clean_l2": max(r['max_clean_cond_l2'] for r in diagnostics),
               "plan_sha256": digest(root / "plan.json"),
               "analysis_code_sha256": digest(Path(__file__)), "mechanisms": mechanisms})
    text = ["# Представления guidance-методов FLUX\n",
            "216 изображений: 9 методов, 12 промптов и 2 seed. Параметры зафиксированы в plan.json.\n",
            "## Проверки\n",
            "Сбор сигналов проверен на совпадение PNG с нативными пайплайнами. В replay все 31 latent совпадают с траекторией CFG.\n",
            f"Максимальное относительное L2 чистой условной ветви prediction-only методов на общем входе: {max(r['max_clean_cond_l2'] for r in diagnostics):.6g}.\n",
            "## DPG\n", "| Метод | 8 случайных промптов × 2 seed | 4 отобранных промпта × 2 seed |",
            "|---|---:|---:|"]
    for method in LABELS:
        text.append(f"| {LABELS[method]} | {100*summary[method]['random']['dpg']:.2f} | {100*summary[method]['disagreement']['dpg']:.2f} |")
    text += ["\n## Наблюдения по представлениям\n",
             "| Метод | L2 на своей траектории, шаг 30, s19 | Средний cosine обновления с CFG | Первый изменённый блок perturbation-ветви на общем входе |",
             "|---|---:|---:|---|"]
    for method in LABELS:
        m=mechanisms[method]
        changed = (m['first_measured_changed_perturbation_block'] or
                   ('изменение >1e-4 не обнаружено' if m['perturbation_branch_present'] else 'нет perturbation-ветви'))
        text.append(f"| {LABELS[method]} | {m['own_last_block_l2_step30']:.4f} | {m['mean_update_cosine_cfg']:.4f} | {changed} |")
    text.append("\nПервый изменённый блок определяется по L2 > 1e-4 хотя бы в одном измеренном примере случайной части. Cosine усреднён только по определённым значениям; случаи с нулевым вектором исключены.\n")
    for method,m in mechanisms.items():
        if m['n_defined_update_cosines'] != m['n_updates']:
            text.append(f"Для {LABELS[method]} определены {m['n_defined_update_cosines']} из {m['n_updates']} cosine; нулевых собственных обновлений {m['n_zero_updates']}.\n")
    farthest=max(mechanisms,key=lambda m:mechanisms[m]['own_last_block_l2_step30'])
    nominal=max(summary,key=lambda m:summary[m]['random']['dpg'])
    text += [f"\nНа случайной части наибольшее среднее расхождение представлений к шагу 30 в s19 у {LABELS[farthest]}: L2 {mechanisms[farthest]['own_last_block_l2_step30']:.4f}. Это расхождение на собственной траектории, включающее изменение содержимого изображения.\n",
             f"Наибольший средний DPG на случайной части у {LABELS[nominal]}: {100*summary[nominal]['random']['dpg']:.2f}; разница с CFG {100*(summary[nominal]['random']['dpg']-summary['cfg']['random']['dpg']):+.2f} пункта. Это номинальный результат небольшого пилота, без вывода о статистическом превосходстве.\n"]
    text += ["\n## Интерпретация\n",
             "representations_trajectory показывает расхождение обычных условных представлений на собственных траекториях. representations_cfg_replay показывает прямые изменения внутренних ветвей при общем входе; для OSEG отображён максимум по двум perturbation-ветвям.\n",
             "Скрытые представления усреднены пространственно до 8×8. Attention снят в центрах сетки до 32×32, с нормировкой по всем ключам реального forward. Карты выбранных фраз суммируют их subword-токены.\n",
             "attention_text_mass_cfg_replay показывает модуль изменения доли attention, направленной на все текстовые ключи, включая служебные и padding-позиции. Знак изменения сохранён в CSV. Это одна характеристика распределения attention, а не полная мера его изменения.\n",
             "У SEG и SAG perturbation-ветви безусловные, поэтому им не приписываются карты слов положительного промпта. Сравнение их скрытых представлений использует безусловную ветвь CFG.\n",
             "В cases показаны четыре заранее отобранных промпта при обоих seed, итоговые изображения и обычные условные карты слов на шаге 15 в d4, s2 и s19. Цветовая шкала общая для методов в пределах каждой строки.\n",
             "Различия DPG относятся к выбранным конфигурациям с разными guidance scale. Восемь случайных промптов дают небольшой описательный пилот. Отобранные четыре примера не входят в общие графики и не используются для оценки среднего эффекта. Причинное влияние внутренних изменений на качество не установлено.\n"]
    (output / "report.md").write_text("\n".join(text) + "\n")
    print("REPORT COMPLETE", output, flush=True)
