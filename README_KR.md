<div align="center">

# PyTorch Template

[English](README.md) | [한글](README_KR.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7+-ee4c2c.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/Optuna-integrated-blue.svg)](https://optuna.org/)
[![W&B](https://img.shields.io/badge/Weights_%26_Biases-supported-FFBE00.svg)](https://wandb.ai/)

**YAML 하나. 명령어 하나. 완전한 연구 파이프라인.**

*단순한 PyTorch 보일러플레이트가 아닌 — CLI 도구와 AI 에이전트 skill을 갖춘 완전한 실험 파이프라인.*

</div>

```bash
# 1. GPU 시간을 낭비하기 전에 먼저 검증
python -m cli preflight configs/my_run.yaml --device cuda:0

# 2. 학습 (또는 HPO 실행)
python -m cli train configs/my_run.yaml --optimize-config configs/my_opt.yaml

# 3. HPO 결과 분석
python -m cli hpo-report --opt-config configs/my_opt.yaml

# 4. 상위 트라이얼을 새 시드로 재학습: val로 선택, test로 보고
python -m cli hpo-finalize configs/my_run.yaml configs/my_opt.yaml --top-k 3 --n-seeds 5

# 5. 최종 모델을 held-out test 분할에서 평가
python -m cli evaluate --project MyProject --group <group> --split test
```

---

## 왜 이 템플릿인가?

| 문제 | 해결책 |
|------|--------|
| 수 시간의 GPU 학습 후에야 설정 오류를 발견 | `preflight`가 수 초 만에 배치 1개의 순전파+역전파를 실행 — 학습 시작 전에 shape 불일치, 잘못된 import, NaN 그래디언트, GPU OOM을 모두 잡아냄 |
| 스크립트 전반에 흩어진 실험 설정 | 실험당 단일 frozen YAML — 실행 전 완전히 검증됨 |
| 프로젝트마다 학습 루프를 새로 작성 | 콜백 기반 루프 — 루프 자체를 수정하지 않고 확장 가능 |
| "내 머신에서는 됐는데..." | 실행마다 Python/PyTorch/CUDA/GPU/git 해시 전체 출처 기록 |
| 수동 하이퍼파라미터 튜닝 | Optuna + PFL 프루너로 가망 없는 트라이얼 조기 가지치기 |
| HPO가 끝나도 결과가 블랙박스 | `hpo-report`로 파라미터 중요도(fANOVA), 경계 경고, 상위-K 트라이얼의 시드 간 표준편차와 주의사항 확인 |
| HPO 최적값이 낙관적으로 편향됨 (winner's curse) | `hpo-finalize`가 상위 트라이얼을 새 시드(또는 K-fold 교차검증)로 재학습해 val로 선택하고, 선택된 트라이얼만 test로 평가 |
| 시드에 취약한 설정이 study에서 이김 | `seed_aggregate: mean_std` 또는 `worst`로 나쁜 시드 기준으로 평가; `hpo-finalize`가 불안정한 후보를 표시 |
| 검증 손실을 모델 선택과 최종 보고에 함께 사용 | `(train, val, test)` 3분할; 최종 수치는 `evaluate --split test`로 |
| 묵시적 과적합 또는 그래디언트 폭발 | `GradientMonitorCallback`과 `OverfitDetectionCallback`이 자동 감지 후 W&B에 로깅 |
| 지난달 결과를 재현할 수 없음 | 결정론적 다중 시드 학습 + 체크포인트 재개 |

---

<div align="center">

## 전체 파이프라인

```
configs/my_run.yaml          ← 모든 것을 YAML 하나에 정의
        │
        ▼
python -m cli preflight      ← 수 시간이 아닌 수 초 만에 오류 포착
        │
        ▼
python -m cli train \        ← Optuna + PFL 프루너로 HPO 실행
  --optimize-config ...
        │
        ▼
python -m cli hpo-report     ← 파라미터 중요도, 경계 경고, 상위-K 트라이얼
        │
        ▼
python -m cli hpo-finalize   ← 상위-K를 새 시드로 재학습, val로 선택, test 보고
        │
        ▼
python -m cli train \        ← 최적 파라미터로 최종 다중 시드 학습
  configs/my_best.yaml
        │
        ▼
python -m cli evaluate       ← held-out test 분할에서 평균 ± 표준편차, 95% CI
```

</div>

**Phase 1 — 설정 생성.** YAML 하나에 모델, 옵티마이저, 스케줄러, criterion, 시드, 그리고 importlib을 통해 임의의 `load_data()` 함수를 가리키는 `data` 필드를 정의합니다. 코드 수정 없이 데이터셋 교체 가능.

**Phase 2 — Pre-flight 검사.** 전체 실행을 시작하기 전에, `preflight`가 배치 1개의 순전파+역전파 전체를 실행하고 모든 컴포넌트에 대해 pass/warn/fail을 보고합니다.

**Phase 3 — 진단 포함 학습.** 콜백 시스템이 학습 전반에 걸쳐 그래디언트 norm과 train/val 발산을 자동으로 모니터링하고, 모든 내용을 W&B에 로깅합니다.

**Phase 4 — Optuna + PFL 프루너를 활용한 HPO.** PFL 프루너(`pruner.PFLPruner`)는 실행 중인 트라이얼이 **같은 에폭, 같은 시드**에서 상위-K 완료 트라이얼 모두보다 나쁠 때만 가지치기합니다. 또한 **순위 검사**를 통과한 에폭에서만 가지치기합니다: 완료된 트라이얼들에서 해당 에폭의 값과 최종 값의 Spearman 상관계수가 `rank_rho_min`(기본 0.8) 이상이어야 합니다. 순위가 언제 안정되는지는 문제마다 다르므로(실제 HPO study 세 개에서 에폭 5의 상관계수는 0.15, 0.85, 0.22) 고정된 warmup 비율 대신 순위 검사가 가지치기 시점을 정하고, `n_warmup_epochs`는 최소값 역할만 합니다. 꼬리 구간 최소제곱 피팅으로 얻은 예측 최종 손실(`predicted_final_loss`)은 보고용으로만 쓰입니다. 기본 TPE 샘플러는 `multivariate`, `group`, `constant_liar`를 켠 상태로 실행됩니다.

**Phase 5 — HPO 분석.** `hpo-report`가 Optuna SQLite 데이터베이스를 읽어 fANOVA 기반 파라미터 중요도, 경계 경고(탐색 공간 끝에 최적값이 있다면 범위를 넓혀야 한다는 신호), 트라이얼별 시드 간 표준편차가 포함된 상위-K 순위 표, 주의사항 목록을 생성합니다. 이어서 `hpo-finalize`가 상위-K 트라이얼을 HPO에서 쓰지 않은 새 시드로 재학습(프로젝트 `<project>_Final`)해 study의 지표와 시드 집계 방식으로 검증 점수(`val_score`)를 매기고, 가장 좋은 후보를 선택합니다. test 분할은 선택된 트라이얼만 평가하므로 선택에 영향을 주지 않습니다. 각 후보의 `optimism`(양수면 HPO 값이 낙관적)과 최악 시드 편차도 보고합니다.

**Phase 6 — 최종 학습.** 선택된 HPO 파라미터를 `best.yaml`로 저장하고, 다중 시드로 확장해 완전히 학습합니다.

**Phase 7 — 분석.** `analyze`가 시드 하나를 검증 세트에서 설정의 criterion과 metrics로 평가하고, `evaluate --split test`가 그룹의 모든 시드를 held-out test 분할에서 평가해 평균 ± 표준편차와 95% 신뢰구간을 보고합니다.

---

## AI 보조 학습 (Agent Skill)

<div align="center">

![AI Skills Pipeline](assets/ai_skills_pipeline.png)

</div>

이 템플릿에는 Claude Code, Codex, Forge에서 사용할 수 있는 내장 agent skill이 포함되어 있습니다:

```
User: "FluxNet 모델 버전 0.3에 HPO 설정해줘"

Agent: configs/SolarFlux_v0.3/fluxnet_run.yaml 생성
       configs/SolarFlux_v0.3/fluxnet_opt.yaml 생성
       preflight를 실행해 설정 오류 확인
       최적 SPlus + ExpHyperbolicLR 기본값으로 HPO 실행
       hpo-report를 실행해 결과 분석
       hpo-finalize로 상위 트라이얼을 새 시드에서 재확인
       선택된 파라미터 추출 → fluxnet_best.yaml
       최종 다중 시드 학습 시작
       evaluate로 held-out test 손실 보고
```

이 skill에는 도메인 지식이 내장되어 있습니다: SPlus의 올바른 lr 범위(일반적인 1e-5~1e-2가 아닌 1e-3~1e+0, 템플릿 같은 MLP에서는 1e-2~1e+0), hyperbolic 스케줄러에서 `total_steps`를 HPO `epochs`와 동기화해서는 안 되는 이유, AdamW + cosine 대안을 언제 쓰는지(학습 길이가 고정된 실행, 작은 회귀 문제), 그리고 경계 경고를 해석하는 방법. 일일이 외우지 않아도 연구 수준의 기본값을 바로 활용할 수 있습니다.

> 자세한 내용은 [`skills/pytorch-train/`](skills/pytorch-train/)을 참조하십시오.

### 기존 프로젝트 마이그레이션

이전 버전의 템플릿을 기반으로 한 프로젝트가 있다면, **pytorch-migrate** skill이 현재 버전을 감지하고 필요한 업데이트를 자동으로 적용합니다.

**글로벌 skill 설치** (에이전트별 최초 1회):

```bash
python -m cli update-skills --agent claude          # ~/.claude/skills 에 설치
python -m cli update-skills --agent codex           # ~/.codex/skills 에 설치
python -m cli update-skills --agent forge           # ~/forge/skills 에 설치
python -m cli update-skills --agent claude --copy   # 심볼릭 링크 대신 복사
```

**다른 프로젝트에서 사용:**

```bash
cd ~/my-project  # pytorch_template 기반 프로젝트
# 사용하는 에이전트에서:
/pytorch-migrate
```

skill이 누락된 기능(v1~v6)을 감지하고 필요한 마이그레이션만 적용하며, 사용자의 커스텀 모델, 데이터 로더, 콜백은 보존합니다.

## 문서 — 두 가지 Skill, 하나의 파이프라인

이 템플릿에는 같은 파이프라인을 가르치는 두 종류의 skill이 있습니다:

| | AI Agent Skill | Human Skill |
|---|---|---|
| **위치** | `skills/pytorch-train/` | [`docs/`](https://axect.github.io/pytorch_template) |
| **읽는 것** | 설정 규칙, 파라미터 범위, CLI 명령어 | 워크플로우 직관, 설계 결정, 트레이드오프 |
| **배우는 것** | *무엇을* 할지 | *왜* 하는지 |

**[Human Skill 가이드 읽기](https://axect.github.io/pytorch_template)** — 전체 파이프라인, 설정 심화, 콜백 시스템, HPO 전략, 커스터마이징까지 5개 챕터로 구성.

---

## 빠른 시작

```bash
git clone https://github.com/Axect/pytorch_template.git && cd pytorch_template

# 설치 (uv 권장)
uv venv && source .venv/bin/activate
uv pip install -U torch wandb rich beaupy numpy optuna matplotlib \
  scienceplots typer tqdm pyyaml pytorch-optimizer pytorch-scheduler \
  scikit-learn   # scikit-learn: hpo-report의 fANOVA 파라미터 중요도에 필요

# 환경 확인
python -m cli doctor

# 학습 전 설정 검증
python -m cli preflight configs/run_template.yaml

# 모델 아키텍처 미리보기 (학습 없이)
python -m cli preview configs/run_template.yaml

# 학습
python -m cli train configs/run_template.yaml --device cuda:0

# 결과 분석
python -m cli analyze
```

---

## 동작 원리

### 모든 것은 YAML로

```yaml
project: MyProject
device: cuda:0
net: model.MLP                                         # importlib으로 해석 가능한 임의의 경로
optimizer: pytorch_optimizer.SPlus                     # 템플릿 기본값 (대안: torch.optim.AdamW)
scheduler: pytorch_scheduler.ExpHyperbolicLRScheduler  # (대안: CosineAnnealingLR)
criterion: torch.nn.MSELoss
criterion_config: {}
data: recipes.regression.data.load_data                # 임의의 load_data() 함수를 가리킴
metrics: [mae, r2]                                     # 추가 검증 지표, val_mae / val_r2로 로깅
seeds: [89, 231, 928, 814, 269]                        # 다중 시드 재현성
epochs: 50
batch_size: 256
net_config:
  nodes: 64
  layers: 4
optimizer_config:
  lr: 3.e-1
  eps: 1.e-10
scheduler_config:
  total_steps: 50
  upper_bound: 400                                     # 고정된 스케줄 형태, 튜닝하지 않음
  min_lr: 1.e-5
```

`data` 필드는 importlib을 통해 임의의 `load_data()` 함수를 가리킵니다. 한 줄만 바꾸면 데이터셋 교체 — `cli.py`나 `util.py` 수정 불필요.

모든 모듈 경로(모델, 옵티마이저, 스케줄러, criterion, 데이터)는 런타임에 해석됩니다. GPU 사이클이 단 한 번도 소모되기 전에 세 단계의 검증이 실행됩니다:

1. **구조적 검증** — 형식 검사, 비어 있지 않은 seeds, 양수인 epochs/batch_size, module.Class 형식
2. **런타임 검증** — CUDA 가용성, 모든 import 경로의 실제 해석 가능 여부
3. **의미론적 검증** — hyperbolic 스케줄러에서 `upper_bound >= total_steps`, lr 양수 여부, 시드 고유성, 조기 종료 patience와 epochs의 관계

### 콜백 아키텍처

학습 루프는 이벤트를 발생시키고, 각 동작은 독립적이고 우선순위가 정해진 콜백으로 처리됩니다:

![Callback Execution Flow](assets/callback_flow.png)

| 콜백 | 우선순위 | 목적 |
|------|---------|------|
| `NaNDetectionCallback` | 5 | NaN/Inf 손실 감지 및 중단 신호 |
| `OptimizerModeCallback` | 10 | SPlus/ScheduleFree 학습/평가 모드 전환 |
| `GradientMonitorCallback` | 12 | 그래디언트 폭발 감지, grad norm을 W&B에 로깅 |
| `LossPredictionCallback` | 70 | 최종 손실 예측 (`predicted_final_loss`, 보고용) |
| `OverfitDetectionCallback` | 75 | train/val 발산 감지, gap ratio를 W&B에 로깅 |
| `WandbLoggingCallback` | 80 | 모든 지표를 Weights & Biases에 로깅 |
| `PrunerCallback` | 85 | Optuna 프루너에 보고, TrialPruned 발생 |
| `EarlyStoppingCallback` | 90 | patience 기반 조기 종료 |
| `BestWeightsCallback` | 93 | `monitor` 기준 최적 에폭의 가중치를 `best_weights.pt`에 보관 (`restore_best_weights` 또는 HPO `objective: best`일 때) |
| `CheckpointCallback` | 95 | 주기적/최적 모델 체크포인트 저장 |

`TrainingCallback`을 상속하는 것만으로 사용자 정의 동작을 추가할 수 있습니다 — 학습 루프는 전혀 수정 불필요:

```python
class GradientClipCallback(TrainingCallback):
    priority = 15  # GradientMonitorCallback 바로 다음에 실행

    def on_train_step_end(self, trainer, **kwargs):
        torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0)
```

### 실시간 TUI 모니터

**Rust 기반** 터미널 UI가 `metrics.csv`를 읽어 실시간 차트를 렌더링합니다:

<div align="center">

![TUI Monitor](assets/tui_demo.png)

</div>

**주요 기능:**
- Braille 서브픽셀 렌더링을 활용한 손실 곡선 (train/val)
- 학습률 스케줄 및 그래디언트 norm 이력
- 예측 최종 손실 오버레이
- 로그 스케일 토글: 양수 데이터는 `log₁₀`, 혼합 부호는 `symlog₁₀`
- 현재 지표 및 마지막 업데이트 이후 경과 시간을 표시하는 상태 표시줄
- 1.2 MB 정적 바이너리 — 런타임 의존성 없음

**사용법:**

```bash
# 최초 1회 빌드 (Rust 툴체인 필요)
cd tools/monitor && cargo build --release && cd ../..

# 학습과 병행 실행 (별도 터미널에서)
python -m cli monitor                                      # 최신 런 자동 감지
python -m cli monitor runs/MyProject/group/42/metrics.csv  # 특정 파일 지정

# 또는 바이너리 직접 실행
./tools/monitor/target/release/training-monitor runs/MyProject/group/42/
```

| 키 | 동작 |
|----|------|
| `q` / `Esc` | 종료 |
| `l` | 로그 스케일 토글 |
| `←` / `→` | 메트릭 탭 전환 (커스텀 메트릭 로깅 시) |

#### HPO 모니터링

동일한 바이너리로 Optuna SQLite 데이터베이스를 실시간으로 읽어 HPO 진행 상황을 모니터링할 수 있습니다:

```bash
python -m cli monitor --hpo   # .db 파일 자동 감지
```

4개 탭: **Overview** (trial 산점도 + best 수렴 곡선), **Parameters** (파라미터별 산점도 격자), **Best Trial** (현재 최고 trial의 학습 곡선), **Trials** (대화형 테이블 — 행 선택 후 `Enter`로 해당 trial의 학습 곡선 확인).

| 키 | 동작 |
|----|------|
| `+` / `-` | Y축 줌 인/아웃 |
| `↑` / `↓` | Y축 팬 (Trials 탭에서는 행 선택) |
| `r` | Y축 자동 범위 리셋 |
| `x` | X축 로그 스케일 토글 (Parameters 탭) |

### Pre-flight 검사

모든 학습 실행 또는 HPO 작업 전에 실행하세요. 수 시간 후가 아닌 수 초 만에 문제를 잡아냅니다:

```
                         Pre-flight Check
┌─────────────────────────┬────────┬──────────────────────────────────────────┐
│ Check                   │ Status │ Detail                                   │
├─────────────────────────┼────────┼──────────────────────────────────────────┤
│ Import paths & device   │  PASS  │                                          │
│ Semantic validation     │  PASS  │                                          │
│ Object instantiation    │  PASS  │                                          │
│ Data loading            │  PASS  │ train=8000, val=1000, test=1000          │
│ Forward pass            │  PASS  │ output=(256, 1), loss=0.512341           │
│ Shape check             │  PASS  │                                          │
│ Gradient check          │  PASS  │ grad norm=0.034821                       │
│ Optimizer step          │  PASS  │                                          │
│ Scheduler step          │  PASS  │                                          │
│ GPU memory              │  PASS  │ peak=42.3 MB (1 batch)                   │
└─────────────────────────┴────────┴──────────────────────────────────────────┘
All pre-flight checks passed.
```

머신이 읽을 수 있는 출력이 필요하다면 `--json`을 사용하세요 (agent skill이 자동 파싱에 활용). 데이터 함수가 `(train, val)`만 반환하면 preflight가 held-out test 분할이 없다고 WARN을 표시합니다:

```bash
python -m cli preflight configs/my_run.yaml --device cuda:0 --json
```

### HPO 분석

HPO 완료 후 `hpo-report`를 실행해 Optuna가 찾은 결과를 이해하세요 — 최적 파라미터가 무엇인지뿐 아니라, 탐색 공간이 충분히 넓었는지도 확인할 수 있습니다:

```
Study: my_study (MyProject_Opt.db)
Trials: 50 total, 38 completed, 11 pruned, 1 failed

Best Trial #23
  Value: 0.003241
  Group: MLP_n_64_l_4_SP_lr_9.1e-01_EHLS_t_150_u_300_m_1e-06
  optimizer_config_lr: 0.912
  net_config_layers: 4

         Parameter Importance
┌─────────────────────────┬──────────────────────────────────────┐
│ Parameter               │ Importance                           │
├─────────────────────────┼──────────────────────────────────────┤
│ optimizer_config_lr     │ 0.8741 ██████████████████████████    │
│ net_config_layers       │ 0.1259 ████                          │
└─────────────────────────┴──────────────────────────────────────┘

Boundary Warnings:
  optimizer_config_lr=0.912 at UPPER boundary [1e-3, 1e+0]
```

경계 경고는 옵티마이저가 더 넓은 탐색 범위에서 이득을 볼 수 있다는 의미입니다. `log: true` 파라미터는 5% 여유를 로그 공간에서 잽니다. Skill이 이를 자동으로 감지해 재실행 전에 범위를 넓히도록 안내합니다. 상위-K 표에는 트라이얼별 시드 간 표준편차가 함께 표시되고, **Caveats** 목록이 중요도를 계산할 수 없는 경우(오류 메시지 포함, 예: scikit-learn 미설치), 불안정한 중요도(완료된 트라이얼 30개 미만), 최적-차순위 차이가 표준오차의 2배 미만인 경우를 알려 줍니다.

Study의 최적값은 같은 시드와 같은 검증 분할에서 잡음이 섞인 여러 트라이얼 중 최소값이므로 낙관적으로 편향됩니다. `hpo-finalize`가 이를 보정합니다:

```bash
python -m cli hpo-finalize configs/my_run.yaml configs/my_opt.yaml --top-k 3 --n-seeds 5
```

상위-K 완료 트라이얼을 study가 쓰지 않은 시드로 `<project>_Final` 프로젝트에 재학습하고, study의 지표와 시드 집계 방식으로 검증 점수를 매겨 가장 좋은 후보를 선택합니다(`--cv-folds K`를 주면 고정된 검증 분할 대신 train+val에 대한 K-fold 교차검증 점수를 씁니다). test 분할은 선택된 트라이얼만 평가하므로(평균 ± 95% 신뢰구간) 선택에 영향을 주지 않습니다. 표에는 각 후보의 `optimism`(양수면 HPO 값이 낙관적)과 최악 시드 편차가 함께 나오고, 시드에 취약한 후보는 `UNSTABLE`로 표시됩니다. 보고서는 `runs/<project>_Final/finalize_<study>.json`에 저장됩니다.

HPO 목적 함수로 로깅되는 어떤 지표든 쓸 수 있습니다: optimize 설정에 `metric: val_r2`와 `direction: maximize`를 지정하고(run 설정의 `metrics:`에 `r2`가 있어야 함), `seed_aggregate: mean | mean_std | worst`로 시드 값을 트라이얼 값으로 합치는 방식을 정합니다.

---

## 확장하기

<details>
<summary><strong>사용자 정의 모델</strong></summary>

```python
# my_model.py
class MyTransformer(nn.Module):
    def __init__(self, hparams: dict, device: str = "cpu"):
        super().__init__()
        # hparams는 YAML의 net_config에서 직접 전달됨
        self.d_model = hparams["d_model"]
```

```yaml
net: my_model.MyTransformer
net_config:
  d_model: 256
  nhead: 8
```

</details>

<details>
<summary><strong>사용자 정의 손실 함수</strong></summary>

```yaml
criterion: my_losses.FocalLoss
criterion_config:
  gamma: 2.0
  alpha: 0.25
```

</details>

<details>
<summary><strong>사용자 정의 지표</strong></summary>

```yaml
metrics: [mse, mae, r2, my_module.MyMetric]   # 내장: mse, mae, r2, accuracy
```

각 지표는 매 에폭 전체 검증 세트에서 한 번 계산되어 `metrics.csv`와 W&B에 `val_<name>`으로 로깅됩니다. `evaluate`와 `analyze`도 같은 지표를 보고합니다. 어떤 지표든 학습과 HPO의 기준으로 쓸 수 있습니다: `monitor: val_r2`(조기 종료, `mode: max`), `checkpoint_config.monitor`, optimize 설정의 `metric`(`direction: maximize`). 각 지표 클래스는 `greater_is_better`로 방향을 선언하며, 방향과 맞지 않는 mode나 direction은 거부됩니다. 레지스트리를 직접 사용할 수도 있습니다:

```python
from metrics import MetricRegistry
registry = MetricRegistry(["mse", "mae", "r2", "my_module.MyMetric"])
results = registry.compute(y_pred, y_true)
```

</details>

<details>
<summary><strong>사용자 정의 데이터</strong></summary>

`(train_dataset, val_dataset, test_dataset)`을 반환하는 `load_data()` 함수가 있는 모듈을 생성하고, 설정에서 해당 경로를 지정하세요:

```python
# recipes/myproject/data.py
def load_data():
    # 데이터셋 구성
    return train_dataset, val_dataset, test_dataset
```

검증 분할은 조기 종료, 체크포인트, 가지치기, HPO 선택에 쓰이고, test 분할은 `evaluate`와 `hpo-finalize`에서만 쓰입니다. `(train_dataset, val_dataset)`만 반환해도 동작하지만, 그러면 편향 없는 최종 추정치를 얻을 수 없습니다.

```yaml
data: recipes.myproject.data.load_data
```

`cli.py`나 `util.py` 수정 불필요. 완전한 예시는 [`recipes/regression/`](recipes/regression/) 및 [`recipes/classification/`](recipes/classification/)을 참조하십시오.

</details>

---

## 프로젝트 구조

```
pytorch_template/
├── cli.py              # CLI: train, preflight, validate, preview, doctor, analyze, evaluate, hpo-report, hpo-finalize, monitor, update-skills
├── config.py           # RunConfig (frozen, 3단계 검증) + OptimizeConfig
├── util.py             # Trainer, run(), 데이터 로딩, evaluate_group(), finalize_study()
├── callbacks.py        # 13개 내장 콜백 + CallbackRunner
├── checkpoint.py       # CheckpointManager + SeedManifest
├── provenance.py       # 환경 캡처 + 설정 해싱
├── pruner.py           # Optuna용 PFL 프루너
├── metrics.py          # 지표 레지스트리 (MSE, MAE, R2, accuracy)
├── model.py            # 내장 MLP
├── configs/            # YAML 설정 템플릿
├── recipes/            # 예제 레시피 (회귀, 분류)
├── tests/              # 단위 테스트
├── docs/               # 사람을 위한 Skill 가이드 (여러분이 읽는 문서)
└── skills/             # Agent Skills (pytorch-train, pytorch-migrate)
```

---

## CLI 참조

| 명령어 | 설명 |
|--------|------|
| `python -m cli train <config> [--device DEV] [--optimize-config OPT]` | 학습 또는 HPO 실행 |
| `python -m cli preflight <config> [--device DEV] [--json]` | Pre-flight 검사: 배치 1개 순전파+역전파, shape/그래디언트/메모리 |
| `python -m cli validate <config>` | 구조적 + 런타임 설정 검증만 실행 |
| `python -m cli preview <config>` | 모델 아키텍처 및 파라미터 수 출력, 학습 없음 |
| `python -m cli doctor` | Python, PyTorch, CUDA, wandb, 필수 패키지 확인 |
| `python -m cli hpo-report [--db DB] [--opt-config OPT] [--top-k K] [--json]` | HPO 결과 분석: 파라미터 중요도, 경계 경고, 상위-K와 시드 간 표준편차, 주의사항 |
| `python -m cli hpo-finalize <config> <opt-config> [--top-k K] [--n-seeds N] [--seeds a,b] [--cv-folds K] [--device DEV] [--json]` | 상위-K HPO 트라이얼을 새 시드 또는 K-fold 교차검증으로 재학습; val로 선택, 선택된 트라이얼만 test ± 95% CI 보고 |
| `python -m cli evaluate [--project P] [--group G] [--split train\|val\|test] [--device DEV] [--json]` | 그룹의 모든 시드를 한 분할(기본 `test`)에서 평가: 손실 + 지표, 평균 ± 표준편차, 95% CI |
| `python -m cli analyze [--project P] [--group G] [--seed S] [--device DEV]` | 시드 하나의 검증 손실 + 지표 (설정의 criterion 사용) |
| `python -m cli monitor [PATH] [--interval MS] [--list]` | 실시간 TUI 모니터 실행 (또는 가용한 런 목록 표시) |
| `python -m cli update-skills [--agent AGENT] [--copy] [--uninstall]` | Claude Code, Codex, Forge용 skill 설치/업데이트 |

## 라이선스

[MIT](LICENSE)

## 감사의 글

- [pytorch-optimizer](https://github.com/kozistr/pytorch_optimizer) — SPlus를 포함한 옵티마이저 컬렉션
- [pytorch-scheduler](https://github.com/Axect/pytorch_scheduler) — ExpHyperbolicLR를 포함한 스케줄러 컬렉션
- [Optuna](https://optuna.org/) — 하이퍼파라미터 최적화 프레임워크
