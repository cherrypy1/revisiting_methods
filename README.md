# Training-free guidance и Attend-and-Excite для FLUX.2

Репозиторий содержит единый pipeline для `black-forest-labs/FLUX.2-klein-base-4B`, десять training-free guidance methods, три способа совместить guidance с Attend-and-Excite и pilot APG + A&E + CONFORM. Генерация и валидация запускаются одной командой через независимые Slurm jobs. Старые pipelines и campaign YAML сохранены для проверки parity и истории экспериментов.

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

## APG + A&E + CONFORM

Pilot объединяет три training-free correction в одном denoising loop. A&E усиливает самый слабый subject, CONFORM притягивает карты объекта и его атрибутов и разводит разные semantic groups, после чего APG выполняет guidance step.

Обозначения:

```text
L_A = 1 - min_s max_p A_s(p)
L_C = multi-positive InfoNCE(CONFORM)
g_A = grad_z L_A
g_C = grad_z L_C
```

spaCy создаёт semantic group для каждого noun chunk. Корень `NOUN/PROPN` используется как A&E subject, а сам корень и его `amod`, `compound`, `nummod`, `poss` modifiers получают общий CONFORM label. A&E subtoken groups и CONFORM semantic groups хранятся отдельно. Если слово разбито Qwen на несколько subtokens, на каждой итерации выбирается subtoken с максимальной сглаженной активацией.

CONFORM использует те же нормализованные FLUX attention maps, что A&E. A&E считает loss на исходной карте `64x64`. Для CONFORM карта сначала проходит area pooling до `16x16`, затем Gaussian `3x3`, `sigma=0.5`; similarity считается как cosine, `tau=0.5`. Detached maps предыдущего denoising step добавляются как дополнительные positive и negative examples и не меняются внутри refinement. Если нет одновременно positive и negative pairs, `L_C=0`, но A&E продолжает работать.

Доступны шесть aliases:

| Alias | Итоговое направление latent correction |
|---|---|
| `apg_adaptive_pcgrad` | равные веса нормализованных `g_A`, `g_C`; при конфликте из `g_C` удаляется компонента против `g_A` |
| `apg_adaptive_need` | веса пропорциональны текущим ошибкам; цель с ошибкой ниже `0.05` отключается, при конфликте защищается более нужная цель |
| `apg_adaptive_curriculum` | шаги `0..4`: A&E; `5..9`: `0.5/0.5`; `10..14`: `0.25/0.75` в пользу CONFORM; на совместных шагах PCGrad |
| `apg_joint_c025` | raw gradient `grad_z(L_A + 0.25 L_C)` |
| `apg_joint_c050` | raw gradient `grad_z(L_A + 0.50 L_C)` |
| `apg_joint_c100` | raw gradient `grad_z(L_A + 1.00 L_C)` |

Adaptive-варианты сохраняют норму исходного `g_A`, поэтому нормализация направлений не увеличивает update. Если `g_A=0`, используется норма `g_C`. Fixed-joint варианты не нормализуются: это сохраняет точный gradient заявленной scalar objective.

Во всех шести aliases correction применяется к общему latent и затем одинаково передаётся positive и negative APG branches. APG получает `w=10`, `eta=0`, reverse momentum `-0.5`, `radius=0` и делает один scheduler step. `radius=0` означает, что APG clipping отключён в выбранной FLUX-конфигурации. Так latent correction не умножается дополнительно на guidance scale.

Это адаптация исходных методов к FLUX.2, а не неизменённый код статей. Оригинальные A&E и CONFORM работали с Stable Diffusion attention и CLIP tokens. Оригинальный CONFORM использовал вручную заданные token groups, 50 denoising steps, refinement на `0/10/20` и прекращал optimization после шага 24. Здесь используются Qwen offsets, автоматические spaCy groups, FLUX blocks `d0..d4`, 30 steps и общий A&E schedule `0..14` с refinement на `0/6/12`. APG пересчитан в `x0`-пространстве FlowMatch и использует corrected positive latent как scheduler anchor.

Для контролируемого эксперимента доступен отдельный manifest с 50 авторскими prompts:
`experiments/conform_manual50/prompts.json`. В нём `token_groups` заданы вручную как списки lexical members. Последний member группы используется как A&E root, а все members получают общий CONFORM label. Во время запуска phrases разрешаются в Qwen offsets и token IDs; разрешённые spans, IDs и dominant subtokens сохраняются в `run.json` и sidecars. В этом режиме spaCy-группы не используются.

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
    conform.py             semantic groups, InfoNCE и gradient composition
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

Перед запуском A&E/CONFORM отдельно проверяются spaCy, Qwen offsets, локальный FLUX snapshot, InfoNCE, PCGrad и внутренние attention API закреплённого Diffusers:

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

Точный набор можно передать через comma-separated `--prompt-ids`. Для OneIG используется `category/prompt_id`, поскольку ID повторяются между категориями:

```bash
~/_.venv/.venv/bin/python -m cfgbench run \
  --model flux2_klein_base \
  --method cfg \
  --attend off \
  --benchmark oneig \
  --prompt-ids object/187,text/053,reasoning/005 \
  --stage generate
```

`--walltime 2:00:00` переопределяет лимит конкретной Slurm job. Walltime, shard size и остальные Slurm resources не входят в fingerprint.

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

## Ночной APG + A&E + CONFORM pilot

Сначала запускается один prompt самого сложного adaptive-варианта:

```bash
cd ~/inference
module load gnu14/14.1
~/_.venv/.venv/bin/python tools/check_attend.py
~/_.venv/.venv/bin/python -m cfgbench run \
  --model flux2_klein_base \
  --method apg_adaptive_pcgrad \
  --attend latent \
  --benchmark geneval \
  --prompt-ids 00082 \
  --stage generate \
  --seed 0 \
  --samples 1 \
  --shard-size 1 \
  --walltime 2:00:00 \
  --gpu-type v100 \
  --output-root outputs/apg_conform_smoke
```

После успешного smoke ночной launcher отправляет `7 methods x 3 benchmarks = 21` независимую job, по одной V100 и по пять prompts в каждой:

```bash
cd ~/inference
module load gnu14/14.1
bash tools/launch_apg_conform_pilot.sh
```

Семь методов: APG-only baseline и шесть aliases из таблицы выше. Везде используются seed `0`, одно изображение, 30 steps, shard size `5`, walltime `2:00:00`, без validation. Фиксированные prompts:

| Benchmark | Prompt IDs |
|---|---|
| GenEval | `00082, 00084, 00353, 00453, 00457` |
| OneIG | `object/187, object/179, text/053, text/041, reasoning/005` |
| DPG | `partiprompts82, partiprompts72, partiprompts25, 109, partiprompts56` |

Launcher идемпотентен: повторная команда использует те же fingerprints, не дублирует активные jobs и отправляет только недостающие изображения.

## CONFORM manual50

Этот эксперимент предназначен для визуального сравнения APG с CONFORM при одинаковых ручных semantic groups. Он не запускает GenEval, OneIG или DPG validation: у новых prompts нет официальных benchmark annotations.

Из корня `~/inference` на кластере отправляются ровно четыре generation jobs:

```bash
cd ~/inference
module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
bash tools/launch_conform_manual50.sh
```

Методы: `apg` baseline и `apg_joint_c025`, `apg_joint_c050`, `apg_joint_c100`. Все jobs используют seed `0`, одно изображение на prompt, одну V100, shard size `50` и walltime `12:00:00`. Результаты записываются в `outputs/conform_manual50/`, а ручные groups дополнительно сохраняются внутри каждого `run.json`.

После завершения jobs плиточки собираются так:

```bash
cd ~/inference
~/_.venv/.venv/bin/python tools/make_conform_manual50_tiles.py
```

Локально скопированные изображения можно обработать той же командой из корня репозитория, указав `--root` и `--out`. Будут созданы десять плиточек в `results/conform_manual50/tiles/`, по пять prompts и четыре method columns в каждой.

## CONFORM DPG manual40

Манифест `experiments/conform_dpg_manual40/prompts.json` содержит 40 настоящих DPG-Bench prompts с ручными `token_groups`. Полные 1065 ID сортируются так же, как в DPG adapter, делятся на 40 последовательных диапазонов, после чего из каждого диапазона выбирается один prompt генератором с seed `20260911`. В манифесте сохранены стратегия выборки и исходная позиция каждого prompt.

```bash
cd ~/inference
module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
~/_.venv/.venv/bin/python tools/check_attend.py
bash tools/launch_conform_dpg_manual40.sh
```

Launcher создаёт четыре generation jobs: чистый APG и `apg_joint_c025`, `apg_joint_c050`, `apg_joint_c100`. В каждой job 40 одинаковых prompts, seed `0`, одно изображение, одна V100 и walltime `12:00:00`. Результаты сохраняются отдельно в `outputs/conform_dpg_manual40/`.

После синхронизации результатов строятся восемь плиточек по пять prompts:

```bash
~/_.venv/.venv/bin/python tools/make_conform_manual50_tiles.py \
  --root outputs/conform_dpg_manual40 \
  --out results/conform_dpg_manual40/tiles
```

Таблица `generated/5` для всех runs:

```bash
cd ~/inference
root=outputs/apg_conform_pilot/flux2_klein_base
for method in apg apg_adaptive_pcgrad apg_adaptive_need apg_adaptive_curriculum apg_joint_c025 apg_joint_c050 apg_joint_c100; do
  attend=latent; [[ "$method" == apg ]] && attend=off
  for bench in geneval oneig dpg; do
    base="$root/$bench/$method/$attend"
    run=$(find "$base" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)
    n=0; [[ -n "$run" ]] && n=$(find "$run/items" -name 'sample_0.png' -type f 2>/dev/null | wc -l)
    printf '%-26s %-7s %s/5\n' "$method" "$bench" "$n"
  done
done
```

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

Sidecar содержит prompt, seed, generation params, fingerprint, metrics и attention metadata. Для A&E сохраняются subjects, spans, token IDs, dominant tokens, losses и число refinement iterations. Для hybrid runs дополнительно сохраняются semantic groups, `L_A`, `L_C`, gradient norms, cosine conflict, adaptive weights, positive/negative counts, detached-previous-map flag и APG update norms.

## Воспроизводимость

Сначала нужно сравнить `attend=off` с сохранёнными полными pipelines на одинаковых seeds для всех десяти методов. Затем проверяются CFG в трёх A&E-режимах и полная матрица допустимых method/mode на одном prompt. Старый код находится в `inference/pipelines/flux2_klein_base/*.py`, старые launch scripts и holder-pool находятся в `inference/legacy/`.

Метрики для статьи можно синхронизировать и пересчитать так:

```bash
inference/tools/sync_per_prompt_scores.sh hse-hpc inference
python3 inference/tools/bootstrap_main_table.py
```
