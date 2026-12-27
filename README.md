# PitchFormer (PitchNPU)

**Ultra-Low-Latency Tiny Transformer NPU for Baseball ABS & Pitch-Type Classification on Zynq-7020 (Zybo Z7-20)**

**PitchFormer**는 야구 투구 궤적 시퀀스($T=8$ 프레임, `(x, y, z, v)`)를 입력받아 **① ABS 스트라이크/볼 판정** 및 **② 구종 분류(직구/슬라이더/커브)**를 1 ms 이내 초저지연으로 수행하는 **순수 Verilog RTL 기반 Tiny Transformer NPU** 프로젝트입니다. Vitis HLS의 자동 생성 대신 PE, Systolic Array, 순수 정수 Softmax/RMSNorm, Ping-Pong Double Buffer, AXI4-Lite/AXI-DMA 래퍼를 직접 설계해 SoC/NPU 아키텍처 역량과 정량적 성능 최적화를 입증하는 것을 목표로 합니다.

---

## Key Hardware Features

* **Pure-Integer Tiny Transformer (Bit-Exact Python ↔ RTL)**
  * 부동소수점(FP32) 및 하드웨어 나눗셈기 없이 100% 정수 연산(`INT8 × INT8 → INT32`, Dyadic `(M, S)` Scale-Shift Requantization)으로 구현
  * **Hardware-Friendly Non-Linear Ops**: Leading-One Detection + 64-entry LUT 기반 **Integer Softmax** (`ExpLUT` + `RecipLUT`) 및 **Integer RMSNorm** (`InvSqrtLUT`)
* **4×4 Weight-Stationary Systolic Array**
  * 모든 텐서 차원(`T=8, F_in=4, D=16, d_k=8, D_ff=32, C_pad=8`)을 `4`의 배수로 정렬하여 16개 PE(Processing Element)의 100% 공간 정렬 달성
* **Baseline vs. Optimized 정량 비교 실험**
  * **Baseline (Single Buffer)** vs. **Optimized (Ping-Pong Double Buffer, Ready/Valid Handshake)** 간 총 추론 사이클, 메모리 Stall 비율, PE 가동률, Vivado 합성 면적(LUT/FF/BRAM/DSP) 및 최대 동작 주파수($F_{\max}$) 비교
* **Zybo Z7-20 SoC 통합**
  * ARM Cortex-A9 (PS) ↔ AXI4-Lite (제어/성능 카운터) + AXI-DMA (고속 타일/가중치 스트리밍) ↔ PitchFormer NPU IP (PL)

자세한 아키텍처 및 비트 단위 연산 명세는 [Doc/architecture.md](Doc/architecture.md)를 참고하세요.

---

## Directory Structure

```text
PitchNPU/
├── sw/               # Python 투구 물리 데이터셋, Tiny Transformer 학습, Bit-Accurate INT8 Golden Model, .hex 추출
├── rtl/              # 순수 Verilog RTL (pe.v, systolic_array.v, requant.v, int_softmax.v, int_rmsnorm.v, 버퍼, FSM, axi_wrapper.v)
├── tb/               # iverilog / Verilator / cocotb + pytest 기반 Bit-exact 자동 검증 테스트벤치
├── sim/              # Makefile, 시뮬레이션 빌드 산출물 및 파형(.vcd/.fst)
├── fpga/             # Zybo Z7-20 Vivado Block Design(AXI-DMA) 제약/스크립트 및 Vitis IDE ARM C 드라이버
├── Doc/             # 아키텍처 명세서, 블록도, Single vs. Double Buffer 및 ARM vs. NPU 성능 비교 그래프
├── requirements.txt  # Python 의존성 패키지 목록
└── README.md
```

---

## 4-Step Implementation Roadmap

| 단계 | 핵심 내용 | 완료 기준 (Done) |
| :---: | :--- | :--- |
| **Step 1** | **Python 골든 모델 & 데이터셋** | 물리 기반 투구 궤적 데이터 생성 → Tiny Transformer 학습 → 100% 정수 Bit-Accurate Golden Model & LUT 구현 → `.hex` 테스트 벡터/가중치 추출 |
| **Step 2** | **코어 RTL & Single Buffer Baseline** | `pe.v`, `systolic_array.v`, `requant.v`, `int_softmax.v`, `int_rmsnorm.v`, Single Buffer + FSM 설계 및 Python 골든 모델과 100% Bit-exact 일치 검증 |
| **Step 3** | **Ping-Pong Double Buffer 최적화** | `Ready/Valid` 핸드셰이크 기반 Double Buffer 업그레이드 및 Baseline 대비 총 사이클·Stall 감소율·PE 가동률 비교표/그래프 작성 |
| **Step 4** | **Zybo Z7-20 SoC 통합 & 실측** | AXI4-Lite + AXI-DMA 래핑 → Vivado Bitstream 생성 → Vitis C 드라이버로 보드 실동작 및 ARM CPU 단독 실행 대비 가속 배수 측정 |

---

## Ubuntu Environment Setup

RTL 설계·시뮬레이션·Bit-exact 검증은 우분투 CLI 환경에서 오픈소스 툴체인(`iverilog`, `Verilator`, `GTKWave`, `cocotb`)으로 빠르게 수행한 뒤, Step 4에서 Vivado/Vitis로 합성 및 보드 업로드를 진행합니다.

```bash
# 1. RTL 시뮬레이터, 파형 뷰어 및 Python 가상환경 패키지 설치
sudo apt update
sudo apt install -y build-essential git make cmake \
    iverilog verilator gtkwave yosys \
    python3 python3-pip python3-venv

# 2. 프로젝트 루트에서 Python 가상환경 생성 및 패키지 설치
cd /home/jmlee/Antigravity/PitchNPU
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
