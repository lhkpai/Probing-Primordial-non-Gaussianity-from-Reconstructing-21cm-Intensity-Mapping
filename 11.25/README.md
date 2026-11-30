# 11.25：修正中微子设置与 f_NL 约定后的七参数 Fisher 预测

入口是 [11.25-interferometer-telescopes.ipynb](11.25-interferometer-telescopes.ipynb)。
五台干涉阵（SKA-MID、CHIME、HIRAX、Tianlai、MeerKAT），Δz = 0.01，Fisher 总波数上限 k ≤ 0.363 Mpc⁻¹。
比较两种解析分母 P_HI² 与 (P_HI + P_N)²，各自加入条件恢复散布 P_HI²·Ã（线性与 spline 插值），
并给出传统前景截断 |k∥| ≥ 0.01 Mpc⁻¹ 的对照，以及加入 CMB 先验后的约束。

## 相对 9.16 的物理改动

详见 notebook 第一个单元，共 7 项：

1. 暗能量：CLASS 设 `Omega_Lambda=0`，w₀ 控制全部暗能量（9.16 中 w₀ 只控制约 −0.15% 的残余流体）。
2. h 计入有质量中微子 ω_ν = 0.06/93.14：h = 0.67348（9.16 为 0.67197）。
3. ln A_s 中心差分改用绝对步长 0.01（9.16 为 2.5% 相对步长，约 0.50）。
4. CLASS 设 `N_ur=2.0328`，N_eff = 3.046、σ8 = 0.811（9.16 为 N_eff = 4.057、σ8 = 0.754）。
5. f_NL 项的 CAMB 转移函数使用与 CLASS 一致的中微子设置和新的 h。
6. 转移函数在 CAMB 低 k 平台归一化（9.16 在 k = 0.002h 处归一化，f_NL 项系数偏小约 3%）。
7. f_NL 采用与 Planck 先验相同的 CMB 约定，D_md = g₀·D₀，g₀ = 0.788（9.16 为 LSS 约定）。

执行方面：红移节点由 `n_workers=16` 个进程并行，两种分母在同一遍积分中算出。
以 Tianlai 复算核对，`Config(class_n_ur=None, fnl_convention="LSS")` 与 11.20 结果的参数误差相对差 ≤ 1.3×10⁻¹²。

## 文件

| 位置 | 用途 |
| --- | --- |
| `11.25-interferometer-telescopes.ipynb` | 运行入口：配置、Fisher 计算、汇总表、完整参数表、体素噪声图、S/N 图与协方差系数对比图 |
| `forecast_1125.py` | 信号模型（CLASS、CAMB）、仪器噪声、Noise 接入、Fisher 积分、两种分母、传统截断、并行执行 |
| `plot_snr_916.py` | 功率比与逐红移／累积 S/N 图；notebook 中把其 `forecast` 模块替换为 `forecast_1125` |
| `baofisher_k.py` | 本次运行实际使用的 `radiofisher/baofisher_k.py`，与 `9.16/baofisher_k.py` 相同 |
| `outputs_1125/` | 运行结果（见下） |

## 依赖（不在本文件夹中）

- `bao21cm_master/radiofisher/`（仓库根目录）：`experiments.py`、`camb_wrapper.py` 等与本次运行使用的版本相同；
  `baofisher_k.py` 用本文件夹中的版本。基线文件在 `bao21cm_master/array_config/`
  （`nx_SKAM190_dec30.dat`、`nx_CHIME_800.dat`、`nx_TIANLAI_1000.dat`、`nx_MKREF2_dec30.dat`；HIRAX 按 6–200 m 均匀基线处理）。
- Noise 标定：`noise_hkl.py` 与 `noise_hkl_N200.h5`（约 420 MB），位于
  `/mnt/xiaodong/luantch/LSS21cm_freeloadXD/PosiRestore/FisherMess/noise_hkl/`，未上传。
- CLASS（classy v3.3.0）、`threadpoolctl`；CAMB Fortran 可执行文件仅在转移函数缓存
  `transfer_bf_cache_<hash>.dat` 缺失时调用。
- 代码中的路径为绝对路径（`PROJECT_DIR`、`BAO_ROOT`、`NOISE_ROOT`、`noise_file`、`output_dir`），在其他机器运行需相应修改。
- 重新计算体素方差（`run_all`）还需要 `9.16/voxel_modes_916.py`；notebook 日常运行不需要。

## 输出：`outputs_1125/`

| 文件 | 内容 |
| --- | --- |
| `voxel_noise_<survey>.csv/.joblib` | 体素热噪声方差输入，从 9.16 复制，与 9.16 使用的文件逐字节相同，运行时不重算 |
| `fisher_<survey>.joblib` | Fisher 矩阵与元数据（N_eff、σ8、f_NL 约定、g₀、Noise 来源等） |
| `constraints_<survey>.csv` | 默认模型（分母 P_HI²）的七参数误差，含传统截断两列，共 8 列 |
| `fisher_denominator_comparison.csv/.joblib` | 两种解析分母 × 五台望远镜 × 七个参数，共 70 行；joblib 含全部矩阵及传统截断记录 |
| `noise_interpolation_comparison.csv/.joblib` | Noise 线性与三次样条插值的对比 |
| `noise_coverage_<survey>.csv`、`noise_coverage_all_surveys.csv` | 逐红移节点的 RMS、有效域状态、模式覆盖与 Noise/解析分母比值 |
| `noise_calibration_summary.json` | 各望远镜的 Noise 标定支持范围 |
| `run_config.json` | 本次运行配置 |
| `voxel_noise_all_surveys.png` | 体素噪声方差与基线覆盖图 |
| `snr_power_ratio.png`、`snr_by_redshift.png`、`snr_by_redshift.csv`、`snr_diagnostics.joblib` | 功率比图、逐红移及累积 S/N 图及其数据 |

## 说明

- notebook 中第 2–8 个单元的已存输出与 `outputs_1125/` 一致。第 10 个单元的已存输出来自一次中断的运行；
  S/N 图和数据来自之后的完整运行。该单元末尾新加的 P_HI²、(P_HI + P_N)²、D_mock 对比图（z = 1，k⊥ = 0.10 Mpc⁻¹）
  尚未在已存输出中显示，重新运行该单元即可看到。
- notebook 末尾“输出说明”单元列出的 `validation.json`、`execution_summary.json`、`voxel_noise_all_surveys.csv`
  不由 11.25 生成。
- 已知局限（与 9.16 相同）：HI 偏置与 T_b 固定，不作为冗余参数边缘化；CMB 先验矩阵沿用原设置，来源未核实。
