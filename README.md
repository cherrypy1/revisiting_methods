# Training-free guidance и Attend-and-Excite для FLUX.2

Репозиторий содержит единый pipeline для `black-forest-labs/FLUX.2-klein-base-4B`, десять training-free guidance methods и три способа совместить guidance с Attend-and-Excite. Генерация и валидация запускаются одной командой через независимые Slurm jobs. Старые pipelines и campaign YAML сохранены для проверки parity и истории экспериментов.

## Что реализовано

Поддерживаются `no_cfg`, `cfg`, `cfgpp`, `cfg0s`, `apg`, `tcfg`, `pag`, `sag`, `seg` и `oseg`. Для каждого метода доступны режимы Attend-and-Excite:

| Режим | Positive latent | Negative latent |
|---|---:|---:|
| `off` | `x` | `x` |
| `latent` | `x + delta` | `x + delta` |
| `positive` | `x + delta` | `x` |
| `negative` | `x` | `x - delta` |

Здесь `delta = x_A&E - x`. Для `no_cfg` допустимы только `off` и `latent`.

Guidance methods возвращают terms `(coefficient, role, velocity)`:

| Метод | Формула |
|---|---|
| no-CFG | `P` |
| CFG | `(1-s)N + sP` |
| CFG++ | `(1-s_t)N + s_tP` |
| CFG-Zero* | CFG после zero-init и optimized unconditional scaling |
| TCFG | `(1-s)N_tcfg + sP` |
| PAG | `N + s(P-N) + p(P-P_pag)` |
| SAG | `N + s(P-N) + a(N-N_sag)` |
| SEG | `N + s(P-N) + e(N-N_seg)` |
| OSEG | `P + (s-1)(P-N_pert) + o(P-P_pert)` |
| APG | projected update в `x0`-пространстве |

В `off` и `latent` velocities сначала объединяются, после чего scheduler вызывается один раз. В `positive` и `negative` каждый term переводится в следующий latent по FlowMatch Euler:

```text
x_next = x_role + (sigma_next - sigma) * velocity
```

После этого role-specific результаты складываются с коэффициентами метода. APG отдельно строит positive и negative `x0`, выполняет projection и использует positive latent как scheduler anchor.

## Attend-and-Excite

Subjects автоматически извлекаются через spaCy как корни `NOUN` и `PROPN`. Qwen offsets связывают их с токенами полного chat template. Для фраз из нескольких subtokens на каждой итерации выбирается token с максимальной сглаженной активацией.

Attention probe собирает image-query to text-key attention из `d0..d4`. В каждом слое softmax считается по всем text keys, затем карты усредняются по heads и layers. После этого значения для действительных токенов prompt умножаются на `100` и проходят повторный softmax, как в официальном Attend-and-Excite. Probe останавливает forward после `d4`, а processors guidance method восстанавливаются перед обычным denoising pass.

Параметры протокола:

- active steps: `0..14` из 30;
- thresholds: `0: 0.05`, `6: 0.5`, `12: 0.8`;
- step size: линейно `20 -> 10`;
- smoothing: `3x3`, `sigma=0.5`, reflect padding;
- loss: `max_s(1 - max(A_s))`;
- refinement: максимум 20 итераций, затем обычный A&E update текущего шага.

Для неоднозначных prompts можно передать YAML с точными фразами:

```yaml
object/000:
  - red fox
  - wooden table
reasoning/017:
  - Eiffel Tower
```

Файл подключается через `--subjects configs/subjects.yaml`. Ключ имеет формат `category/prompt_id`.

## Архитектура

```text
inference/
  cfgbench/
    cli.py                 единая точка входа
    runs.py                fingerprint, resume и планирование shards
    core/direct_slurm.py   независимые sbatch jobs
    core/worker.py         generation и validation worker
    benchmarks/            GenEval, DPG-Bench, OneIG-Bench
  pipelines/flux2_klein_base/
    pipeline.py            общий FLUX denoising loop
    attend.py              subjects, offsets, probe, loss, refinement
    guidance/              formulas и attention processors
    cfg.py, pag.py, ...    старые полные pipelines для parity
  configs/
    flux2_klein_base/      проверенные параметры методов
    campaigns/             старые campaign YAML для reference
  tools/                   установка, sync и отчётные утилиты
  legacy/                  старые launch scripts, holder-pool и generation code
```

Новая модель добавляется через model adapter и отдельный общий pipeline. Runner, benchmark adapters, fingerprint и Slurm launcher от модели не зависят.

## Установка

На кластере используется основной venv `~/_.venv/.venv`. Для GenEval validation нужен отдельный `~/.venv_geneval_eval`.

```bash
cd ~/inference
module load gnu14/14.1
~/_.venv/.venv/bin/python tools/install.py
```

Installer закрепляет Diffusers на коммите `3467efa65a27e4b4c3caa6e01ebb9ca035e14674` из рабочего cluster venv и устанавливает `en_core_web_sm`.

Benchmark assets по умолчанию ищутся в `~/geneval-bench`, `~/OneIG-Benchmark` и `~/ELLA`.

Проверка основной среды:

```bash
cd ~/inference
~/_.venv/.venv/bin/python tools/install.py --only verify
~/_.venv/.venv/bin/python -m cfgbench prompts geneval
~/_.venv/.venv/bin/python -m cfgbench prompts oneig
~/_.venv/.venv/bin/python -m cfgbench prompts dpg
```

Перед запуском Attend-and-Excite отдельно проверяются spaCy, Qwen offsets, локальный FLUX snapshot и внутренние attention API закреплённого Diffusers:

```bash
module load gnu14/14.1
~/_.venv/.venv/bin/python tools/check_attend.py
```

## Синхронизация

Команда с локальной машины:

```bash
rsync -az ~/HSE/2course/lab/src/inference/ hse-hpc:~/inference/
```

Старые `outputs/` не переносятся в новый layout и не изменяются.

## Генерация

Запуск CFG + positive Attend-and-Excite на полном GenEval:

```bash
cd ~/inference
~/_.venv/.venv/bin/python -m cfgbench run \
  --model flux2_klein_base \
  --method cfg \
  --attend positive \
  --benchmark geneval \
  --stage generate
```

По умолчанию используются все prompts, одно изображение на prompt, seed `0`, 30 steps и один V100. Размер generation shard равен 100 для `off` и 25 для режимов A&E. Его можно изменить через `--shard-size`.

Для воспроизводимого случайного subset используются `--limit` и `--sample-seed`. Одинаковый `sample-seed` выбирает одинаковые prompts для всех методов.

Один prompt для smoke test:

```bash
~/_.venv/.venv/bin/python -m cfgbench run \
  --model flux2_klein_base \
  --method cfg \
  --attend latent \
  --benchmark geneval \
  --prompt-id 00000 \
  --stage generate
```

Запуск всех методов без A&E:

```bash
cd ~/inference
for method in no_cfg cfg cfgpp cfg0s apg tcfg pag sag seg oseg; do
  ~/_.venv/.venv/bin/python -m cfgbench run \
    --model flux2_klein_base \
    --method "$method" \
    --attend off \
    --benchmark geneval \
    --stage generate
done
```

CLI отправляет обычные независимые `sbatch` jobs и сразу завершается. Повтор той же команды вычисляет тот же fingerprint, проверяет PNG, fingerprint в sidecar и активные job IDs, затем отправляет только недостающие shards.

## Статус, resume и отмена

Путь run печатается после запуска. Его можно передать следующим командам:

```bash
~/_.venv/.venv/bin/python -m cfgbench status outputs/runs/flux2_klein_base/geneval/cfg/positive/FINGERPRINT

~/_.venv/.venv/bin/python -m cfgbench run \
  --run outputs/runs/flux2_klein_base/geneval/cfg/positive/FINGERPRINT \
  --stage generate

~/_.venv/.venv/bin/python -m cfgbench cancel outputs/runs/flux2_klein_base/geneval/cfg/positive/FINGERPRINT
```

`cancel` вызывает `scancel` только для активных jobs этого run.

## Валидация

Validation не запускается, пока весь выбранный generated set не готов. Уже заполненные `metrics` в sidecars повторно не считаются.

```bash
~/_.venv/.venv/bin/python -m cfgbench run \
  --run outputs/runs/flux2_klein_base/geneval/cfg/positive/FINGERPRINT \
  --stage validate
```

Чтобы провалидировать только уже готовые изображения, пока generation jobs продолжают работать:

```bash
~/_.venv/.venv/bin/python -m cfgbench run \
  --run RUN_DIR \
  --stage validate \
  --allow-partial
```

В validation shard попадают только изображения, готовые на момент команды. Повторный запуск подбирает новые изображения и пропускает уже заполненные метрики.

Для OneIG можно отправлять категории отдельно:

```bash
~/_.venv/.venv/bin/python -m cfgbench run --run RUN_DIR --stage validate --category reasoning
~/_.venv/.venv/bin/python -m cfgbench run --run RUN_DIR --stage validate --category object
~/_.venv/.venv/bin/python -m cfgbench run --run RUN_DIR --stage validate --category text
```

Если `--category` не указан, создаются три независимые OneIG jobs. GenEval validation запускается через `~/.venv_geneval_eval/bin/python`; DPG и OneIG используют `~/_.venv/.venv/bin/python`.

| Validation | Walltime | GPU |
|---|---:|---:|
| GenEval | 5:00:00 | 1x V100 |
| DPG-Bench | 1:20:00 | 1x V100 |
| OneIG reasoning | 1:20:00 | 1x V100 |
| OneIG text | 1:20:00 | 1x V100 |
| OneIG object | 6:00:00 | 1x V100 |

## Outputs и fingerprint

Каждый run хранится отдельно:

```text
outputs/runs/<model>/<benchmark>/<method>/<attend>/<fingerprint>/
  run.json
  manifest.jsonl
  jobs.json
  shards/
  logs/
  items/<category>/<prompt_id>/sample_0.png
  items/<category>/<prompt_id>/sample_0.json
```

Fingerprint включает checkpoint модели, resolved method config, selectors, seed, prompts, subject overrides и исходники общего pipeline, A&E и guidance. Slurm partition, GPU, CPU, walltime и shard size в fingerprint не входят.

Sidecar содержит prompt, seed, generation params, fingerprint, metrics и A&E metadata: subjects, spans, token IDs, dominant tokens, losses и число refinement iterations.

## Воспроизводимость

Сначала нужно сравнить `attend=off` с сохранёнными полными pipelines на одинаковых seeds для всех десяти методов. Затем проверяются CFG в трёх A&E-режимах и полная матрица допустимых method/mode на одном prompt. Старый код находится в `inference/pipelines/flux2_klein_base/*.py`, старые launch scripts и holder-pool находятся в `inference/legacy/`.

Метрики для статьи можно синхронизировать и пересчитать так:

```bash
inference/tools/sync_per_prompt_scores.sh hse-hpc inference
python3 inference/tools/bootstrap_main_table.py
```
