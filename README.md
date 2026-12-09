# skyrmion-z2-vortex-crossover

세 결합 삼각격자 Heisenberg 반강자성체(J_AB, J_BC, J_CA)에서 공선(S²) ↔ 비공선(SO(3)) 경계를 넘을 때
스커미온이 ℤ₂ 소용돌이 쌍으로 바뀌는 과정을 다룬 계산 자료입니다.
모형과 경계식은 `stuffed-honeycomb-magnetism` 저장소의 논문(식 7, 14)을 입력으로 씁니다.

상태: 탐색 단계의 계산 노트. 아래 "확인된 것 / 확인되지 않은 것"을 먼저 읽어 주세요.

## 기호

- 부격자 A, B, C. Lieb–Mattis(공선) 상태에서 B(hub)가 아래, A·C가 위. `n = -S_B/S`.
- `P = J_AB J_BC - J_CA (J_AB + J_BC)` : P = 0이 1/J 삼각부등식 경계(논문 식 7). P > 0 공선, P < 0 비공선.
- `T = J_AB J_BC J_CA` : A–B–C 삼각 고리 가중치(논문 식 5).
- 연화 모드: `u_A = J_BC φ`, `u_B = 0`, `u_C = -J_AB φ` (φ는 n에 수직인 접벡터장).
- 최근접 거리 a = 1, 단위포 넓이 `A_cell = 3√3/2`, 에너지는 단위포당 S² 단위.

## 결과 요약

### 1. Lieb–Mattis 영역의 입력값 (`scripts/lm_inputs.py`, `figures/fig6`)

| 양 | 식 |
|---|---|
| 스핀 강성 | ρ_s = S² (J_AB + J_BC − J_CA)/√3 = 2 S² d_hub/√3 |
| Goldstone 마그논 | ω = (3/2) S (J_AB + J_BC − J_CA) k² |
| 내부 모드 갭 (h = 0) | Δ₋ = −h₋, Δ₊ = h₊ |
| 자이로 결합 | 단위포당 알짜 스핀 S → 단위포당 자속양자 2SQ |

선형 스핀파 수치와 대조: Γ점 갭 5자리, k² 계수 0.1% 이내 (`data/lm_inputs_output.txt`).

### 2. 벌어짐 장의 2차 유효이론 (`scripts/canting_check.py`)

```
F1 = (3/4) J_CA (J_BC − J_AB) φ·(∇²n)_⊥
F2 = (3/2)(J_AB + J_BC) P [1 − (∇n)²/4] |φ|²
     + (3/4) T [ |Dφ|² + (φ·∂_i n)² − |φ|² (∇n)² ]
```

- F1의 원천 (∇²n)_⊥는 Belavin–Polyakov 스커미온에서 0. dice 거울선(J_AB = J_BC)에서는 계수도 0.
- T 항은 시그마 모형의 Jacobi 연산자와 같고 등각 텍스처에서 Π†Π ≥ 0. 영모드는 정칙 접벡터장(Q = 1이면 복소 3개).
- 따라서 순수 교환 모형에서 스커미온 내부는 벌크와 같은 점 P = 0에서 연화된다.

격자 에너지와 대조: 균일·변조·나선 텍스처에서 6자리, 스커미온 위 정칙 모드의 2차 에너지는 자연 척도의 10⁻³ 이하
(`data/canting_check_output.txt`).

### 3. P < 0, R ≪ ξ: ℤ₂ 소용돌이 쌍 (`scripts/quartic_check.py`, `figures/fig7`)

```
E_cond = (3/2) P²/T            (닫힌 삼각형 조건에서 정확)
r = (3/2)(J_AB + J_BC) P,  u = (3/4)(J_AB + J_BC)² T
φ0² = 2|P| / [(J_AB + J_BC) T],  ξ² = T / [2 (J_AB + J_BC) |P|]
```

φ = c₂ (w − w₁)(w − w₂), |c₂| = φ0/2R, w₂ = −w₁, t = |w₁|²/R² 일 때

```
ΔE = E_cond (R²/A_cell) (π/3) (t⁴ − 2t² + 7)   →  최소 t = 1
ΔE_min = (2π/√3) (P²/T) R²
```

- 두 영점(= 세 부격자가 공선인 점 = ℤ₂ 소용돌이)은 n_z = 0 고리 위 정반대 두 점.
- 부격자별로는 서로 어긋난 스커미온 셋. A–C 중심 간격 R/(2ξ).
- 격자 대조(P = −2×10⁻⁴, R = 6, 9, 12): 15개 점이 1–5% 이내, 최소 위치 t = 0.88, 0.93, 0.94
  (`data/quartic_check_output.txt`).
- 주의: 유한 원판에서 T 항이 남기는 잔여분이 신호와 비슷한 크기라, P = 0에서 따로 계산해 뺐다
  (`scripts/finite_size_diagnostic.py`, `data/finite_size_diagnostic_output.txt`).

### 4. DMI로 안정화한 스커미온의 고전 완화 (`scripts/dmi_relax.py`, `scripts/dmi_scan.py`, `figures/fig8`)

모형: `E = Σ [J_ij S_i·S_j + D_ij·(S_i × S_j)] − h Σ S_i^z`, `D_ij = d J_ij ẑ × δ_ij`, d = 0.4, h = 0.25, S = 1, L = 72 (주기 경계).
벌크 up-up-down 상태는 h < h₋(J)에서 불안정해진다.

- 거울선 (J_AB = J_BC = 1): 벌크 전이(J_CA = 0.542)보다 먼저, J_CA = 0.45–0.50 사이에서 스커미온 내부가
  자발적으로 비공선이 된다. A와 C 중심이 벌어지고(0.52 → 1.28 → 2.10) 스커미온이 타원으로 늘어난다.
- 일반 (J_AB = 1, J_BC = 0.7): 처음부터 축대칭 벌어짐이 유도된다. A와 C 스커미온의 반지름이 달라지고
  (R_A 4.4 → 5.5, R_C 3.9 → 3.2) 중심에서 벌어짐이 0이다. 중심은 어긋나지 않는다.
- 벌크 전이를 넘으면 두 경우 모두 스커미온이 계 크기의 줄무늬로 늘어난다. 이 변수에서는 비공선 쪽에
  고립된 스커미온 상태가 없어서, 3절의 ±R 예측은 DMI가 있는 경우에 대해 검증하지 못했다.

자료: `data/dmi_scan_*.csv`(관측량), `data/dmi_states_*.npz`(완화된 스핀 배열, `spins[k]`는 `J_CA[k]`에 대응).

## 확인된 것 / 확인되지 않은 것

확인됨 (격자 수치와 대조):
- 1–3절의 닫힌 식.

확인되지 않음:
- 2–3절은 시험 꼴(u_B = 0) 안에서의 결과. 제한 없는 완화는 하지 않았다.
- R ≫ ξ 극한의 추정(영점이 R/√3로 이동)은 Coulomb 기체 논리에 의한 것이고 수치 확인이 없다.
- 4절은 변수 한 조합, 계 크기 하나에서의 탐색 계산이다. 줄무늬로의 불안정이 유한 크기·주기 경계의 영향을
  얼마나 받는지 보지 않았다. 거울선에서의 선행 전이 시작점도 0.45와 0.50 사이라는 것까지만 안다.
- 문헌 조사는 몇 번의 검색에 그쳤다. 2–3절의 내용이 기존 문헌에 없는지는 확인하지 못했다.
  관련 문헌: Osorio et al., PRB 100, 220404 (2019); Ulloa & Nunez (2016);
  Takashima, Ishizuka & Balents, PRB 94, 134415 (2016).

## 파일

```
scripts/   figs.py                    위상결함·텍스처 개념도 (fig1–5)
           lm_inputs.py               1절 (fig6)
           canting_check.py           2절
           quartic_check.py           3절 (fig7), canting_check.py를 불러 씀
           finite_size_diagnostic.py  3절의 유한 크기 잔여분 진단
           dmi_relax.py, dmi_scan.py  4절 (fig8)
figures/   fig1–fig8
data/      각 스크립트의 출력과 4절의 스핀 배열
```

스크립트는 `scripts/` 폴더에서 실행하며 그림과 `data/`를 현재 폴더에 씁니다. 필요 패키지: numpy, scipy, matplotlib.
