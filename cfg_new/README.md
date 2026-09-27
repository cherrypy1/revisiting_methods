# cfg_new: адаптеры SANA-1.5 и TIIF-Bench для cfgbench

Снято с кластера (`hse-hpc:~/geneval`, источник истины — локальная копия репо местами отстаёт)
2026-09-27. Пути внутри повторяют раскладку репозитория, так что содержимое кладётся поверх
чекаута cfgbench как есть.

## SANA 1.5 1.6B — 10 методов гайданса

| файл | что |
|---|---|
| `pipelines/sana/methods.py` | фабрика: грузит `SanaPipeline` (**fp32** — на V100 fp16 даёт NaN при gs≥4.5, bf16 эмулируется и медленнее) и оборачивает трансформер гайданс-обёрткой |
| `pipelines/sana/pipeline_sana_methods.py` | обёртка `_GuidanceWrapper` + attention-процессоры. У SANA self-attention **линейный**, поэтому PAG/SEG/OSEG/SAG переписаны: SEG блюрит query до линейного ядра, OSEG — только ортогональную к key компоненту, SAG блюрит value там, где внимание концентрируется. Подробности в докстринге |
| `pipelines/sana/{no_cfg,cfg,cfgpp,cfg0s,apg,tcfg,sag,pag,seg,oseg}.py` | по фабрике на метод; гиперпараметры метода в `PARAMS` (фиксируются при конструировании обёртки) |
| `configs/sana/*.yaml` | `generation_params` на вызов: 20 шагов, `negative_prompt: ""` (с `None` SANA падает на `.lower()`), gs по методу |
| `configs/campaigns/smoke_sana_methods.yaml` | визуальный смоук: 10 методов × 4 промпта GenEval |

**Зависимость**: `pipeline_sana_methods.py` импортирует общие функции комбинирования
(`apg_combine`, `cfg0s_combine`, `tcfg_combine`, `_gaussian_blur_2d`) из
`pipelines/sd35/pipeline_stable_diffusion_3_methods.py` — он приложен.

**Регистрация**: модель `sana` уже есть в `cfgbench/models/registry.py`
(`for _name in ("sd35", "cosmos2", "sana", "lumina2")`), адаптер общий —
`cfgbench/models/diffusers_adapter.py`. Конфиги метода ищутся в
`configs/methods/sana/<name>.yaml`, затем в `configs/sana/<name>.yaml`.

**Окружение**: `SANA_PATH` — каталог весов (по умолчанию
`/scratch/ws/aaturevich-cfgbench/models/sana15_1.6b`).

**Статус**: все 10 методов генерят без артефактов, ни один не сводится к тихому no-op
(mean |метод − cfg|: no_cfg 51.5 … sag 9.8). Гиперпараметры — перенесённые дефолты, **свип
guidance_scale, как для SD3.5, на SANA не делался**; метрик по SANA пока нет.

## TIIF-Bench (четвёртый бенчмарк)

| файл | что |
|---|---|
| `cfgbench/benchmarks/tiif.py` | адаптер: промпты, оценка, сводка |
| `cfgbench/benchmarks/registry.py` | регистрация (`TIIFAdapter` в `_register_defaults`) |
| `cfgbench/benchmarks/base.py`, `_util.py` | базовый класс и `env_path` — от них зависит адаптер |
| `configs/campaigns/full_sd35_tiif.yaml` | пример кампании: 10 методов × 277 промптов |

**Промпты**: split `testmini`, 277 промптов, 39 измерений (negation, comparison,
differentiation, numeracy, 3D spatial — то, что не меряют GenEval/DPG/OneIG). Берётся
**short**-вариант промпта: 26.6 токенов T5 в среднем, p90 = 52, длиннее 77 лишь 2%, так что
безопасно для любого текстового энкодера. `TIIF_VARIANT=long` — длинный (~134 токена).

**Оценка**: официальный скрипт умеет только OpenAI-совместимый endpoint (gpt-4o), поэтому
судья переписан на **локальный Qwen2.5-VL-7B**: на каждый промпт свой список yes/no-вопросов,
метрика — доля правильных ответов. Если весов судьи нет, `evaluate()` падает, а не пишет
заглушку: непустой блок метрик помечает item как оценённый, и фейковый скор навсегда запёкся
бы в результаты.

**Окружение**: `TIIF_ROOT` — клон TIIF-Bench (по умолчанию `~/TIIF-Bench`),
`TIIF_JUDGE` — веса Qwen2.5-VL (по умолчанию `/scratch/ws/aaturevich-cfgbench/models/qwen25vl7b`),
`TIIF_SPLIT` (`testmini`), `TIIF_VARIANT` (`short`).

## Чего здесь нет

Ядро cfgbench (оркестратор, воркер, SLURM-пул, `config.py`) не копировал — адаптеры
подключаются к нему через два реестра выше.
