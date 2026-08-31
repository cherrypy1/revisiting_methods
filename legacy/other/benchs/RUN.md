# Benchmark Workflow

Все команды ниже запускаются на кластере из `~/cfg_evaluation/`. Установленный
`diffusers` не патчим: методы лежат в `pipelines/<model>/`, параметры в
`configs/<model>/<method>.yaml`.

## 0. Синхронизация

На локальной машине из корня репозитория:

```bash
rsync -az --delete \
  --exclude outputs \
  --exclude prompts \
  --exclude geneval-bench \
  --exclude OneIG-Benchmark \
  --exclude ELLA \
  --exclude .venv_bench \
  --exclude __pycache__ \
  --exclude '*.pyc' \
  ~/HSE/2course/lab/src/benchs/ hse-hpc:~/cfg_evaluation/
rsync -az reqs.txt PROGRESS.md hse-hpc:~/cfg_evaluation/
```

На кластере рабочая папка ожидается такой:

```text
~/cfg_evaluation/
  configs/
  generation/
  pipelines/
  scripts/
  RUN.md
  outputs/
  prompts/
  geneval-bench/
  OneIG-Benchmark/
  ELLA/
  .venv_bench/
```

## 1. Окружение

```bash
ssh hse-hpc
salloc -p normal --gres=gpu:1 -c 4 -t 12:00:00
ssh <job-id-node>

module purge && module load gnu14/14.1
module load singularity/3.9.0
singularity exec --nv /home/assergievskii/pytorch_21.sif bash
source ~/.venv/bin/activate

cd ~/cfg_evaluation
```

Зависимости:

```bash
pip install -U pip setuptools wheel
pip install -r reqs.txt
bash scripts/setup/install_benchmark_eval.sh
```

Если нужен только один evaluator:

```bash
bash scripts/setup/install_geneval_eval.sh
bash scripts/setup/install_dpg_eval.sh
bash scripts/setup/install_oneig_eval.sh
```

Evaluator deps ставятся в `~/cfg_evaluation/.venv_bench`. Основной `.venv`
используется для генерации.

## 2. Prompt Sets

Default prompt mode называется `validation`. Старое имя `evaluation` остается
алиасом для совместимости.

Подготовить validation subset:

```bash
bash scripts/prepare_benchmarks.sh
# то же самое явно:
bash scripts/prepare_benchmarks.sh validation
```

Подготовить фиксированный smoke subset:

```bash
bash scripts/prepare_benchmarks.sh smoke_test
```

Будут созданы:

```text
prompts/validation/
  geneval.jsonl      # 5 prompts per tag, 30 total
  oneig.csv          # 6 prompts per category, about 30 total
  dpg/               # about 30 prompt ids
prompts/evaluation/  # compatibility alias to validation

prompts/smoke_test/
  geneval.jsonl      # 1 fixed prompt per tag
  oneig.csv          # 1 fixed row per category
  dpg/               # 1 deterministic item per category_broad
```

`full_test` в обычном workflow не готовим. Если понадобится позже:

```bash
bash scripts/prepare_benchmarks.sh full_test
```

## 3. Запуск

`bench...`: `geneval`, `oneig`, `dpg` или `all`. Всё после списка бенчей до
`--` считается методами. По умолчанию используется `validation` prompt set.

Раздельный запуск:

```bash
RUN_TAG=val_cfg bash scripts/generate flux2_klein_base geneval dpg cfg pag
RUN_TAG=val_cfg bash scripts/validate flux2_klein_base geneval dpg cfg pag
```

Smoke запускается только явно:

```bash
RUN_TAG=smoke_cfg bash scripts/generate smoke_test flux2_klein_base all cfg
RUN_TAG=smoke_cfg bash scripts/validate smoke_test flux2_klein_base all cfg
bash scripts/smoke_test.sh flux2_klein_base all cfg
```

Combined запуск:

```bash
bash scripts/evaluation.sh flux2_klein_base geneval oneig cfg cfgpp pag sag
bash scripts/evaluation.sh flux2_klein_base dpg seg_sigma10 seg_sigmainf oseg
```

`scripts/evaluation.sh` оставлен для совместимости и запускает combined
`validation` workflow. Во всех режимах генерируется evaluator-compatible набор:
GenEval `--n_samples 4`, OneIG `2x2`, DPG `--pic-num 4`.

Дополнительные аргументы после `--` передаются в каждый запуск `bench.py`:

```bash
bash scripts/evaluation.sh flux2_klein_base geneval cfg -- --skip-eval
bash scripts/generate flux2_klein_base dpg cfg -- --resolution 1024
```

Результаты:

```text
outputs/validation/<model>/
outputs/smoke_test/<model>/
outputs/full_test/<model>/
```

## 4. Python И DataSphere

В notebook cell:

```bash
!cd ~/cfg_evaluation && python3 scripts/evaluate.py --stage generate --model flux2_klein_base --benches all --methods cfg --run-tag val_cfg
!cd ~/cfg_evaluation && python3 scripts/evaluate.py --stage validate --model flux2_klein_base --benches all --methods cfg --run-tag val_cfg
```

Smoke явно:

```bash
!cd ~/cfg_evaluation && python3 scripts/evaluate.py --stage run --mode smoke_test --model flux2_klein_base --benches all --methods cfg
```

## 5. Slurm

`PROJECT_ROOT` в `scripts/slurm_job.sh` по умолчанию равен
`$HOME/cfg_evaluation`.

```bash
sbatch scripts/slurm_job.sh generate flux2_klein_base all cfg
sbatch scripts/slurm_job.sh validate flux2_klein_base all cfg
sbatch scripts/slurm_job.sh generate smoke_test flux2_klein_base all cfg
sbatch scripts/slurm_job.sh smoke_test flux2_klein_base all cfg
```

Через env:

```bash
sbatch --export=ALL,STAGE=generate,MODE=validation,MODEL=flux2_klein_base,BENCHES="geneval dpg",METHODS="cfg pag" scripts/slurm_job.sh
```

## 6. Проверки После Правок

```bash
bash -n scripts/smoke_test.sh
bash -n scripts/evaluation.sh
bash -n scripts/full_test.sh
bash -n scripts/slurm_job.sh
bash -n scripts/prepare_benchmarks.sh
bash -n scripts/generate
bash -n scripts/validate
python3 -m py_compile scripts/evaluate.py scripts/bench.py scripts/common.py scripts/prompts/*.py scripts/eval/*.py generation/diffusers_generate.py
python3 scripts/evaluate.py --stage generate --model flux2_klein_base --benches geneval dpg --methods cfg pag --dry-run
python3 scripts/evaluate.py --stage validate --model flux2_klein_base --benches geneval dpg --methods cfg pag --dry-run
python3 scripts/evaluate.py --stage run --mode smoke_test --model flux2_klein_base --benches all --methods cfg --dry-run
```

После проверок удалить все `__pycache__`.
