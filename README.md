# Street Gaussians on MAN TruckScenes（卡车自动驾驶场景的动态 3DGS 重建）

> **English summary.** An adapter that brings the [MAN TruckScenes](https://registry.opendata.aws/man-truckscenes/) truck dataset
> (6 LiDARs, tractor + trailer, highway speeds) into [drivestudio](https://github.com/ziyc/drivestudio), plus Street
> Gaussians reconstructions of several mini-split scenes on a single 8 GB laptop GPU, and an analysis of where the
> method breaks: fast-moving vehicles on highways.
>
> **Update 2026-12-03: the sensor poses were the main problem.** (1) In the raw TruckScenes `ego_pose` table, roll and pitch
> appear to be applied about the world axes instead of the vehicle axes (our geometric evidence over 7 scenes, not confirmed by
> the dataset authors). (2) drivestudio's camera-pose optimisation is learned for training images only, so test cameras drift
> away from the scene with every training step; this, not over-fitting, is most of what we had reported as "longer training
> hurts". With LiDAR-registered poses and camera optimisation off, all 7 scenes improve: vehicles (1715 held-out
> object-images, 8k steps) 22.8 → 25.5 dB, full image +0.8 to +3.4 dB over the dataset poses. The gain on oncoming vehicles
> is smaller (23.1 → 24.5 dB, mostly from switching camera optimisation off). On nuScenes mini (2 scenes), LiDAR poses plus object
> poses evaluated at each image's capture time raise vehicle PSNR by 2.4 and 1.6 dB over the dataset poses.
>
> Earlier results in this README (density control, BézierGS / SurfaceGS / SplatAD comparisons) were obtained with the dataset
> poses and camera optimisation on. They are kept as a record and marked where a conclusion no longer holds.

![scene 2 decomposition](assets/scene2_decomposition.gif)

*Scene 2（城区，低速）。从上到下：真实相机画面 / Street Gaussians 渲染 / 只渲染静态背景 / 只渲染车辆节点（随 3D 跟踪框移动）。
绿色 = 该部分没有内容（天空由单独的天空模型负责）。完整视频：[assets/scene2_decomposition.mp4](assets/scene2_decomposition.mp4)*

**亮点（30 秒版）**
- **2026-12-03 找到主要原因：传感器位姿不准，以及只优化训练相机。** 用激光雷达逐帧修正位姿并关掉相机优化后，7 个场景全部变好：
  全部车辆 22.8 → **25.5**，迎面车 23.1 → **24.5**（见"位姿修正"）。这也**推翻了下面"训练越久越差是过拟合 / 删点造成的"这个解释**，旧内容保留并标注了更正
- 把**卡车**数据集（6 个 LiDAR、牵引车 + 挂车、高速）接入 drivestudio，跑通 Street Gaussians 动态场景重建
- 7 个场景批量实验（城区 / 高速，不同天气、车速），单张 8 GB 笔记本显卡完成
- 分析失败模式（高速场景车辆差）：用重训和逐帧实验**依次排除**时间对齐、2 Hz 标注插值两个假设，定位到**快车在训练帧上就拟合不好**，问题在重建本身而不是车辆位置（见"分析"）
- **找到原因并修复**：StreetGS 的"删点"规则（出框就删、加点结束后只删不加、每 3000 步重置透明度）会误删**只出现几帧的快车**的点。
  改动后，场景 4 迎面来车（测试帧、逐车 PSNR）**17.2 → 23.7**，7 个场景全部变好（见"迎面来车"）
- **和最新方法同数据、同指标对比**：迎面来车上，改进后的 StreetGS 23.9，高于 SurfaceGS（CVPR 2026 Findings）22.1 和 BézierGS（ICCV 2025）16.4（见"和最新方法对比"）
- **把 SplatAD（CVPR 2025）接入 TruckScenes 并对比**：找到并修复它的官方设置在这份数据上训练发散的原因（每辆车的初始点太多）。
  官方对官方，SplatAD 更好（全图 +3.6 dB）；迎面来车上，改进后的 StreetGS 仍然最好（22.9 vs 20.1）（见"和 SplatAD 对比"）

## 位姿修正（2026-12-03）：主要原因是传感器位姿，不是过拟合

![pose fix](assets/pose_fix_compare.jpg)

*测试帧。左：真实照片；中：数据集位姿；右：激光雷达修正的位姿（两者都关掉相机优化、8k 步、同一种子）。*

### 找到的三个原因

1. **TruckScenes 的 `ego_pose`：横滚和俯仰疑似作用在世界坐标轴上。** 按通常约定（车身坐标轴）去读，误差就随车头朝向变化。
   把它换回车身坐标轴：`R_true = Rz(ψ) · R_ds · Rz(ψ)ᵀ`（ψ 是航向角，航向本身是对的）。
   - 独立检验：把激光雷达配准得到的 1 秒姿态变化当参照（不受整体倾斜影响），7 个场景合并，括号里是斜率 / 相关系数：

     | | 俯仰 | 横滚 | 偏航 |
     |---|---|---|---|
     | 数据集原样 | −0.28 / −0.48 | −0.18 / −0.26 | 1.00 / 1.00 |
     | 换回车身坐标轴 | +0.51 / **+0.87** | +0.50 / **+0.87** | 不变 |

   - 斜率只有 0.5，可能是因为相机和激光雷达装在驾驶室上、`ego_pose` 描述底盘，这一点没有单独验证。
   - 检查过：我们预处理得到的车身旋转和原始 `ego_pose` 完全一致（差 1e-15 度），所以问题在原始表里。
   - **没有得到数据集作者确认**，官方说明里 `ego_pose` 的姿态精度是 0.015°，也没有找到别人报告过。请把这一条当作我们的几何结论，而不是官方已知问题。
2. **drivestudio 只优化训练图的相机位姿（`CamPose`），测试图保持不变。** 训练图的相机修正随步数近似线性变大
   （平均旋转 5k / 15k / 30k 步 = 0.18° / 0.38° / 0.66°，相当于 0.7 / 1.4 / 2.5 像素），测试图是 0，所以练得越久，两者错得越远。
   - **对照**（场景 4 第 32–112 帧，只给测试相机补上前后两个训练帧的平均修正，不读测试图，不重新训练）：

     | 模型 | 迎面车，原样 | 迎面车，补上修正 |
     |---|---|---|
     | 5k 步 | 22.90 | 24.04 |
     | 15k 步 | 19.96 | 23.97 |
     | 官方 30k 步（出框就删） | 17.64 | 22.23 |

   - 直接关掉相机优化（`model.CamPose.optim.all.lr=0`）效果几乎一样（5k：23.91），所以之后都关掉。关掉后，车辆分数在 5k 和 15k 步之间基本不变
     （24.38 / 24.32）。
3. **nuScenes：图像时刻和车框时刻不同步。** drivestudio 每帧只用一个车辆位姿，前视三个相机的拍摄时刻与它平均差约 ±25 ms（最多 87 ms），
   10–15 m/s 的车错位约 0.3 m。TruckScenes 的前相机只差约 2 ms，没有这个问题。
   修正：渲染每张图时，把车辆位姿插值到这张图自己的拍摄时刻（`addon/patches/rigid_z_camera_time.patch`，环境变量 `DS_CAM_TIME` 打开，默认关闭；
   偏移文件由 `pose_fix/mk_camtime.py` 生成）。结果见下面的 nuScenes 表。

### 修正方法（`pose_fix/lidar_posefix.py`）

不读任何图像。先用短到长的帧距找一个固定俯仰偏移，再逐帧把静态激光雷达点配准到前面的地图（点到面、Huber、带先验）。相机、激光雷达和车框一起刚性移动。
**测试帧的激光雷达不参与配准**，它们的位姿由前后训练帧插值得到。隔 0.2 / 0.5 / 1.0 秒的静态地图错位（7 场景平均，cm）：

| 位姿 | 0.2 s | 0.5 s | 1.0 s |
|---|---|---|---|
| 数据集原样 | 6.3 | 12.7 | 20.5 |
| 只换回车身坐标轴（不配准，`mk_swapfix.py`） | 3.4 | 5.5 | 7.9 |
| 再加驾驶室相对底盘的 IMU 晃动 | 2.4 | 4.0 | 6.7 |
| 激光雷达逐帧配准 | 1.7 | 1.9 | 2.1 |

### 结果（TruckScenes 7 个场景，完整序列，8k 步，2 个前相机，种子 0，测试像素完全相同）

"旧"= 以前开着相机优化的训练（数据集位姿）；后两列都关掉相机优化。单位 dB，逐车 PSNR 按像素加权合并。

| 物体（样本数） | 旧 | 数据集位姿 | **激光雷达位姿** |
|---|---|---|---|
| 迎面车（238） | 23.11 | 24.26 | **24.53** |
| 相对速度 5–25 m/s（704） | 22.50 | 24.37 | **25.44** |
| 同向车（773） | 22.87 | 24.87 | **25.76** |
| 全部（1715） | 22.79 | 24.65 | **25.50** |

| 整图 PSNR | 场景 0 | 2 | 3 | 4 | 6 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| 数据集位姿（关相机优化） | 26.65 | 24.66 | 27.20 | 27.65 | 24.29 | 32.08 | 25.58 |
| 激光雷达位姿 | **29.46** | **28.03** | **28.00** | **29.74** | **27.55** | **33.22** | **28.33** |

- 逐个样本看，激光雷达位姿比数据集位姿更好的占 75%，中位数 +0.73 dB。
- **换种子**（场景 4、3，种子 0 / 1，全部车辆）：数据集位姿 24.65 / 24.56 和 24.85 / 24.84，激光雷达位姿 25.01 / 24.91 和 25.43 / 25.42。种子波动约 0.1 dB。

**消融：每一步修正各带来多少**（场景 4 第 32–112 帧，5k 步，相机优化关，种子 0，79 个车辆画面）

| 训练用的位姿 | 整图 | 全部车辆 | 迎面车（57） |
|---|---|---|---|
| 数据集原样 | 27.76 | 24.38 | 23.91 |
| 固定俯仰偏移（激光雷达标定，−1.4°） | 29.28 | 24.75 | 24.35 |
| 只换回车身坐标轴（不配准） | 29.39 | 24.59 | 24.22 |
| 换轴 + 驾驶室相对底盘的 IMU 晃动（不配准） | 29.80 | 24.52 | 24.07 |
| 激光雷达逐帧配准 | **30.05** | **24.95** | **24.65** |

只换坐标轴就拿到整图总提升的约 71%，再加驾驶室 IMU 约 89%，都不需要配准。车辆上换轴的提升小得多（+0.2 dB），车辆的主要收益来自逐帧配准。

**官方设置（30k 步，出框就删）的对照**（同一段窗口、同样的 20 张测试图，单个种子）

| 设置 | 整图 | 全部车辆 | 迎面车 |
|---|---|---|---|
| 官方默认（开相机优化） | 24.90 | 18.29 | 17.64 |
| 官方，只关相机优化 | 27.85 | 23.67 | 23.38 |
| 官方，关相机优化 + 激光雷达位姿 | 30.06 | 23.86 | 23.73 |
| 我们的设置（关掉出框就删，5k 步）+ 激光雷达位姿 | 30.05 | **24.95** | **24.65** |

官方方法只改这两处，整图就和我们的设置打平，但要训练约 80 分钟（30k 步），我们约 13 分钟（5k 步）。车辆上我们的设置还高约 1 dB；我们 5k 和 15k 几乎一样，
所以不像是步数造成的，**可能**来自"出框就删"，但没有做单独的对照。一处不好的结果：官方 30k 加上激光雷达位姿后，相对速度 5–25 m/s 的 12 个画面从 24.69 降到 24.01
（7 个完整场景合并的 704 个画面里，这一组是提升的）。

### 画面对比（都是没有参与训练的测试帧，数字是 PSNR）

![TruckScenes full images](assets/compare_truckscenes_full.jpg)

*TruckScenes 场景 4。左：真实照片；中：官方 30k 默认设置；右：激光雷达位姿 + 关相机优化（5k 步）。这 4 帧是手选的；20 张测试图平均 24.90 → 30.05。*

![TruckScenes oncoming vehicles](assets/compare_truckscenes_vehicles.jpg)

*TruckScenes 迎面车：每辆车取像素最多的测试图，再取最大的 7 辆（固定规则，没有挑选）。从左到右：真实照片、官方 30k 默认、官方 30k 只关相机优化、我们（激光雷达位姿、关相机优化、5k 步）。
相对官方默认 7 辆全部变好；相对"官方只关相机优化"是 4 胜 3 负（第 1、4、6 行官方更高）。*

### nuScenes mini（第二个数据集，同样的算法）

3 个前相机、8k 步、每 8 帧留 1 帧测试、种子 0。另外 3 个 mini 场景（0061、0103、0655）只做了位姿修正，隔 1 秒错位从 4.7 / 5.7 / 6.9 cm 降到 0.5 / 0.5 / 0.6 cm，没有训练。`ego_pose` 的高度在整个 mini 划分里恒为 0，而俯仰 / 横滚有 3–4° 的变化；隔 1 秒的静态地图错位从 17.0 cm（场景 0796）和 8.5 cm（1077）降到 0.8 和 0.7 cm。

| 场景 | 指标 | 默认（开相机优化） | 关相机优化 | 激光雷达位姿 | 激光雷达位姿 + 按拍摄时刻放车 |
|---|---|---|---|---|---|
| 0796（白天） | 整图 / 全部车辆（121） | 21.00 / 18.77 | 21.11 / 19.13 | 22.20 / 20.07 | **22.38 / 21.50** |
| 1077（夜间） | 整图 / 全部车辆（165） | 26.32 / 16.20 | 26.25 / 16.39 | 26.41 / 16.43 | **26.64 / 18.02** |
| 1077（夜间） | 迎面车（38） | 15.35 | 15.48 | 15.26 | **17.54** |

只修位姿时 1077 的车辆几乎没有变化；按每张图的拍摄时刻放车之后提升 1.6 dB，说明这个场景车辆的主要问题是第 3 条。0796 的迎面车只有 4 个样本，不单独解读。

![nuScenes 0796](assets/compare_nuscenes_0796.jpg)

*nuScenes 0796（白天）：最大的 6 个运动目标（固定规则）。从左到右：真实照片、原位姿、激光雷达位姿、再按拍摄时刻放车。第 2 行加上拍摄时刻后略降（21.3 → 21.0）。*

![nuScenes 1077](assets/compare_nuscenes_1077.jpg)

*nuScenes 1077（夜间）：同样的规则。6 个里 5 个比原位姿高，第 5 行变差（18.1 → 17.2）；整体仍然偏糊。*

### 需要说明的地方

- **迎面车受益最小**：相对数据集位姿只多 0.27 dB；从"旧"到现在的提升主要来自关掉相机优化。场景 4 的迎面车提升（+0.07 / +0.13，两个种子）在噪声范围内，场景 3 是 +0.7。
- 测试相机的位姿也被修正过（由前后训练帧插值）。这是"传感器位姿更准"，不是让测试图参与训练；但和别的方法比时，应当让所有方法用同样的位姿。**还没有做这样的公平对照**。
- 完整场景只有 8k 步；TruckScenes 只有两个场景有第二个种子；nuScenes 两个场景、单个种子；消融和官方 30k 只在场景 4 的一段窗口上、单个种子。
- 本仓库不包含 nuScenes 的原始数据；上面两张 nuScenes 对比图含有该数据集的画面裁剪，来源见"致谢与许可"。

复现（drivestudio 根目录，drivestudio 环境；脚本里的 `~/gs/...` 是我们本地用的路径，请按自己的目录修改）：

```bash
# 1. 激光雷达修正位姿（CPU，每个场景几分钟），写到新的数据根目录，不改原数据
python pose_fix/lidar_posefix.py 4 processed_10Hz_lidar --no_test_lidar
python pose_fix/lidar_posefix.py 5 processed_10Hz_lidar --dataset nuscenes --no_test_lidar
# 2. 训练时用新的数据根目录，并关掉相机优化
python tools/train.py ... data.data_root=data/truckscenes/processed_10Hz_lidar/mini model.CamPose.optim.all.lr=0.0
# 3. 用原始数据的车框区域给渲染图打分（两种位姿的测试像素相同）；打分脚本由 other_methods/make_per_instance_from_renders.py 生成
python tools/per_instance_from_renders.py --cfg <数据集位姿的 config> --renders <dir> --out test.csv
```

原始数据：`results/pose_fix/`（每辆车的 CSV、汇总和检验输出）。诊断脚本：`pose_fix/`（坐标轴检验 `diag_frame.py`、`diag_swap_lidar.py`，
相机修正 `diag_campose.py`，nuScenes 时间 `diag_nusc_time.py`，拍摄时刻偏移文件 `mk_camtime.py`）。

## 这个项目做了什么

1. **把卡车数据集接入 drivestudio**（drivestudio 原生只支持 Waymo / nuScenes / PandaSet 等乘用车数据集）
   - `addon/datasets/truckscenes/truckscenes_preprocess.py`：TruckScenes → drivestudio 场景格式
     - **6 个 LiDAR 融合**：每个 LiDAR 用各自时刻的自车位姿变换到世界坐标，再统一到参考帧，避免高速下多雷达之间的运动错位
     - **去掉自车点云**：牵引车 + 挂车会出现在 LiDAR 里，按自车坐标系的盒子剔除
     - 可选 `--deskew_objects`：每个雷达点有自己的时间戳，快车在一圈扫描里会被拉长约 2 m；打开后把框内的点按各自时刻挪回到帧时刻
       （中位移动 0.32 m）。**默认关闭，上面的实验都没有用它**
     - **2 Hz 标注 → 10 Hz**：跟踪框位置线性插值、朝向球面插值（Slerp）
     - 新类别映射（`vehicle.other`、`vehicle.train` → 刚体；`vehicle.ego_trailer` 自己的挂车 → 不建模）
     - 每个场景输出 LiDAR + 跟踪框投影到相机的检查图，确认标定和时间同步正确：

       ![check](assets/scene4_lidar_box_check.jpg)

       *场景 4 第 98 帧（4 个相机）：LiDAR 点按深度着色，白框为 3D 跟踪框。注意左后相机里的蓝色卡车：这一帧不是标注帧，
       框是插值出来的，已经比车身略微靠前，这正是下面"分析"部分的问题。*
   - `addon/datasets/truckscenes/truckscenes_sourceloader.py`、`addon/configs/…`、`tools/patch_drivestudio.py`：注册数据集
2. **在 8 GB 显存笔记本（RTX 4060 + WSL2）上跑通 Street Gaussians**，环境脚本在 `scripts/`
3. **多场景批量实验 + 分析**：城区 / 高速、晴 / 阴、不同车速

## 结果

前 2 个相机（左前、右前），660×314，30k 步；每 8 个时间步留出 1 个作为测试帧（不参与训练）。
下表为 v1 预处理（`--timeline uniform`）的结果。

<!-- RESULTS_TABLE -->
| scene | area | weather | ego km/h | moving objects (median km/h) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | vehicle PSNR | human PSNR |
|---|---|---|---|---|---|---|---|---|---|
| 0 | terminal | clear | 10 | 0/36 (0) | 24.28 | 0.759 | 0.151 | 19.87 | 19.00 |
| 2 | city | overcast | 21 | 48/111 (15) | 23.78 | 0.688 | 0.213 | 22.03 | 18.69 |
| 3 | highway | overcast | 86 | 76/81 (96) | 24.63 | 0.757 | 0.183 | 18.61 | – |
| 4 | highway | overcast | 63 | 91/95 (73) | 25.50 | 0.761 | 0.226 | 18.08 | – |
| 6 | city | clear | 26 | 49/126 (37) | 22.96 | 0.707 | 0.176 | 19.88 | 22.73 |
| 8 | highway | rain | 25 | 116/116 (23) | 30.31 | 0.864 | 0.179 | 23.99 | – |
| 9 | city | clear | 19 | 79/107 (40) | 24.35 | 0.754 | 0.258 | 19.25 | 22.25 |
<!-- /RESULTS_TABLE -->

*mini 划分共 10 个场景，夜间（1）、自车静止（5）、雪天（7）未使用。*

| 高速场景 3（测试帧） | 高速场景 4（测试帧） |
|---|---|
| ![](assets/scene3_test.gif) | ![](assets/scene4_test.gif) |

## 分析：高速场景里，车辆是最薄弱的部分

- **背景**：高速场景的整体 PSNR（24.6 / 25.5）反而高于城区。路面、护栏、天空结构简单，Street Gaussians 重建得很好。
- **车辆**：城区低速场景 2 的车辆 PSNR 为 22.0；两个高速场景只有 18.1–18.6。按周围车辆速度排序：

  | 场景 | 周围运动目标中位速度 | 车辆 PSNR |
  |---|---|---|
  | 2 城区 | 15 km/h | 22.03 |
  | 8 高速堵车 | 23 km/h | 23.99 |
  | 6 城区 | 37 km/h | 19.88 |
  | 9 城区 | 40 km/h | 19.25 |
  | 4 高速 | 73 km/h | 18.08 |
  | 3 高速 | 96 km/h | 18.61 |

  车速越快车辆越差，但不是唯一因素：场景 0（货运站，没有运动目标）车辆 PSNR 也只有 19.87。

![scene 4 vehicle](assets/scene4_vehicle_crop.jpg)

*场景 4 的测试帧：树的位置完全对齐，但卡车整体被渲染到偏前的位置，并且有重影。最初的判断是车辆在该时刻被放错了位置；下面的排查表明，位置不是主要原因。*

排查过程（第 1、2 条已用实验排除，第 3 条是目前的结论，第 4 条是下一步）：

1. **相机时刻与跟踪框时刻不一致（适配层问题，已修复；实验表明不是主因）**：v1 版预处理用"关键帧之间均匀插 4 帧"作为 10 Hz 时间轴，
   再给每个时刻挑最近的照片。实测照片时刻与时间轴平均差 18 ms、最大约 65–98 ms（相机偶尔丢帧时差一整帧）。
   相机位姿用的是照片自己的时刻，但跟踪框是在时间轴时刻插值出来的。相对速度 100 km/h 时，65 ms 就是约 1.8 m 的位置误差。
   - 检查原始数据后发现：前两个相机彼此硬件同步（相差 < 3 ms）、稳定 10 Hz，标注关键帧与相机也只差约 2–4 ms。
   - **修复**（`--timeline camera`，现为默认）：直接用 0 号相机的真实拍摄时刻作为时间轴，跟踪框按**时间戳**（而不是帧号）插值。
     这样照片、相机位姿、跟踪框指向同一时刻。v1 行为保留为 `--timeline uniform`。
   - **修复前后对比（场景 4 重训，其余设置相同）**：

     | 场景 4 | PSNR | SSIM | LPIPS | 车辆 PSNR |
     |---|---|---|---|---|
     | v1 均匀时间轴 | 25.50 | 0.761 | 0.226 | 18.08 |
     | 相机时间轴（修复后） | 25.55 | 0.760 | 0.225 | 18.04 |

     差别在训练随机波动范围内。时间不对齐确实存在、也已消除，但它不是车辆质量差的主要原因。
2. **2 Hz 标注的插值误差（实验表明不是主因）**：96 km/h 下，两次标注之间车辆移动约 13 m，线性插值可能偏离真实轨迹。
   - 训练帧上，每辆车的位姿从该帧的跟踪框开始优化：关键帧是真实标注，其余帧是插值。逐张比较训练帧的车辆 PSNR：

     | 场景 | 关键帧（n=72） | 距关键帧 100 ms（n=136） | 距关键帧 200 ms（n=136） |
     |---|---|---|---|
     | 4 高速 | 21.90 | 21.85 | 21.85 |
     | 3 高速 | 22.16 | 22.34 | 22.40 |
     | 2 城区 | 27.54 | 27.63 | 27.51 |

     7 个场景都没有差别（< 0.2 dB）：插值误差要么很小，要么已被位姿优化修正。
   - 注意：不能在**测试帧**上做这个比较。drivestudio 渲染测试帧时，车辆位姿取前后两帧（训练帧）优化后位姿的平均
     （`models/nodes/rigid.py` 的 `in_test_set` 分支），与该帧自己的跟踪框无关。
3. **快车在训练帧上就拟合不好（目前的结论）**：

   | 场景 | 周围车速 | 车辆 PSNR 训练帧 | 车辆 PSNR 测试帧 | 全图 PSNR 训练帧 |
   |---|---|---|---|---|
   | 0 货运站 | 静止 | 27.9 | 19.9 | 30.7 |
   | 2 城区 | 15 km/h | 27.6 | 22.0 | 27.5 |
   | 8 高速堵车 | 23 km/h | 27.0 | 24.0 | 33.0 |
   | 6 城区 | 37 km/h | 25.3 | 19.9 | 26.9 |
   | 9 城区 | 40 km/h | 23.6 | 19.2 | 27.9 |
   | 4 高速 | 73 km/h | **21.9** | 18.1 | 29.8 |
   | 3 高速 | 96 km/h | **22.3** | 18.6 | 30.6 |

   - 高速场景的训练帧全图拟合得最好（约 30），车辆却只有约 22，比慢速场景低 5 dB：模型在**有监督的帧上**就还原不出快车，
     所以问题不在"没见过的时刻车辆放在哪"（第 1、2 条只影响位置，已排除）。
   - 另外，所有场景从训练帧到测试帧都掉 3–8 dB，最大的是没有运动目标的场景 0：这是与车速无关的普遍泛化问题。
4. **原因已定位（见下一节）**：快车只在少数几帧里出现，StreetGS 的密度控制（删点、重置透明度）会把这些车的点误删，
   而训练越久删得越多。当时列出的其他候选中，卷帘快门后来在 SplatAD 上测过，迎面车最多好约 0.6 dB，不能确定有效（见"卷帘快门测试"）；
   运动模糊和远处车辆像素少没有再单独验证。

复现第 2、3 条（drivestudio 根目录，drivestudio 环境）：

```bash
python tools/per_image_metrics.py --ckpt <run>/checkpoint_final.pth --split train --out <dir>/streetgs_2cams_tr4.csv
python tools/frame_times.py --root <TRUCKSCENES_ROOT> --scene 4 --timeline uniform --out <dir>/frames_004_uniform.csv
python tools/interp_analysis.py --dir <dir> --runs tr4:004_uniform
```

## 迎面来车：从 17.2 到 23.7（定位原因 + 修复）

> **更正（2026-12-03）**：下面把"训练越久越差"归因于删点和过拟合，并得出"少训练占提升的 80%"。后来发现主因是**相机优化只作用于训练图**
> （见"位姿修正"第 2 条）：补上测试相机修正后，官方 30k 从 17.64 升到 22.23，5k 从 22.90 升到 24.04，大部分差距消失。
> 删点规则的事实（日志统计、关掉出框就删的 +0.6 到 +1.3 dB）仍然成立。修正位姿之后，我们的设置比官方 30k 的车辆分数仍高约 1 dB，
> **可能**来自"出框就删"，还没有单独对照（见"位姿修正"里的官方设置表）。下面保留原始记录。

**指标**：官方的"车辆 PSNR"把所有车的像素混在一起，看不出是哪类车差。`tools/per_instance_metrics.py` 给**每辆车单独打分**：
用 3D 框投影和车辆遮罩切出这辆车的像素，在测试帧（每 8 帧留 1 帧，不参与训练）上算 PSNR，再按像素加权合并。
按相对自车的速度分 3 组：同向（< 5 m/s）、中速（5–25 m/s）、**迎面（≥ 25 m/s）**。场景 4 共 120 个迎面车画面。
同一批车的逐车对比用 `tools/compare_pinst.py`；表中所有数字都可以用 `results/oncoming/` 里的 CSV 重算。

**场景 4，测试帧，逐车 PSNR（像素加权）**

| 设置 | 训练步数 | 迎面 | 中速 | 同向 | 全部车 |
|---|---|---|---|---|---|
| 原版 StreetGS | 30k | 17.19 | 19.58 | 17.99 | 17.80 |
| 原版 | 15k | 19.88 | 21.97 | 19.48 | 20.40 |
| 原版 | 8k | 22.38 | 23.98 | 19.89 | 22.71 |
| 原版，**完全未改动的官方代码** | 8k | 22.32 | 23.95 | 19.91 | 22.67 |
| 关掉"出框就删" | 30k | 18.21 | 20.37 | 19.12 | 18.78 |
| 关掉"出框就删" | 15k | 21.42 | 22.85 | 20.74 | 21.79 |
| 关掉"出框就删" + 加点结束后不再删点 | 15k | 22.12 | 23.01 | 21.05 | 22.34 |
| 关掉"出框就删" | 8k | 23.27 / 22.99（2 个随机种子） | 24.43 / 24.44 | 20.78 / 20.43 | 23.50 / 23.29 |
| **关掉"出框就删"** | **5k** | **23.66** | **24.81** | 20.60 | **23.86** |

**原因**（`models/nodes/rigid.py` 的 `refinement_after`、`cull_gaussians`）：

1. **出框就删**（官方开关 `cull_out_of_bound`）：车辆的点一旦跑出 3D 标注框就被删掉。快车的标注框本身就可能偏离
   （公开的标注修正工作 [annotation-correction-3D-boxes](https://github.com/alexandre-justo-miro/annotation-correction-3D-boxes)
   指出 TruckScenes 快车的框可偏约 2.5 m），被删的常常是有用的点。同样步数下，关掉它带来 +0.6 到 +1.3 dB，约占总提升的 20%。
2. **加点结束后只删不加**：官方代码里，过了 `stop_split_at` 就不再加点，但"删透明点"和"每 3000 步重置透明度"**没有跟着停**。
   默认 30k 的训练在后半程还有 3 次重置、约 100 轮只删不加。
   - 日志统计：每次重置后的第一轮删点，会一次删掉**所有运动车辆点的 10–24%**。15k 的训练里，迎面车的点从 26.8 万（3.4k 步）降到 13.7 万（14k 步）。
   - 迎面车只出现 3–6 帧，删掉的点很难再长回来。逐 1000 步测的曲线：测试分在 9k 步左右最高，之后下降；训练帧上的分数也一起下降，说明是**被删坏了**，不只是过拟合。
   - 加点结束后不再删点（新开关 `no_late_prune`）：15k 时 21.42 → 22.12，13k–14k 步的那次大跌消失。但每次重置后的小跌仍在，所以下一个怀疑对象是"重置"本身；后来单独检验过，不是主要原因（见"算法改进"第 1 步）。
3. **训练缩短**（30k → 8k / 5k，其他时间点按比例缩短）：删点的轮数少了。这是总提升的约 80%。

**7 个场景全部变好**（同一套设置：关掉出框就删 + 8k 步；测试帧）：

| 场景 | 迎面车 30k → 8k | 全部车 30k → 8k | 全图 PSNR（官方指标）30k → 8k |
|---|---|---|---|
| 0 货运站 | – | 18.92 → 21.74 | 24.28 → 25.64 |
| 2 城区 | – | 19.92 → 23.29 | 23.78 → 24.50 |
| 3 高速 | 17.45 → 22.58 | 18.38 → 22.89 | 24.63 → 27.02 |
| 4 高速 | 17.19 → 23.27 | 17.80 → 23.50 | 25.50 → 27.47 |
| 6 城区 | – | 19.45 → 23.35 | 22.96 → 24.10 |
| 8 高速堵车 | 20.10 → 24.43 | 23.87 → 26.77 | 30.31 → 31.85 |
| 9 城区 | – | 19.20 → 21.32 | 24.35 → 25.23 |

**需要说明的地方**
- 最好的成绩主要来自"少训练几步"。这是训练设置，不是新算法。训练步数是看场景 4 的测试分挑的，有一定的挑选偏差；不过其他 6 个场景没有参与挑选，用同一设置也全部变好。
- 5k 只跑了 1 个随机种子。8k 的两个种子相差约 0.3 dB，所以 5k 和 8k 谁更好还分不出来。
- 用**完全未改动的官方 drivestudio 代码**也能复现"30k → 8k 大幅变好"（22.32 和 22.38），所以这不是我们改代码造成的。我们自己写的 TruckScenes 预处理还没有和外部参考对照过。
- 这些实验都用 v1 预处理（`--timeline uniform`）。

**代码改动**（`addon/patches/`，用 `bash tools/apply_patches.sh /path/to/drivestudio` 打到官方 drivestudio e59bda4 上；
**所有开关默认关闭**，不设开关时和官方完全一样）：

| 开关 | 作用 | 用在哪里 |
|---|---|---|
| `model.RigidNodes.ctrl.cull_out_of_bound=False` | 官方已有：关掉"出框就删" | 上表所有"关掉出框就删"的实验 |
| `model.RigidNodes.ctrl.no_late_prune=True`（`model.Background.ctrl.no_late_prune` 同理） | 加点结束后不再删点、不再重置透明度 | 15k 实验 |
| `model.RigidNodes.ctrl.soft_decay` / `max_growth_frac` / `max_points` | 用"慢慢变淡"代替重置，并限制点数增长 | 算法改进第 1 步（没有效果） |
| `model.RigidNodes.ctrl.drop_gamma` / `drop_total_steps` | DropGaussian：训练时随机去掉一部分车辆点 | 算法改进第 2 步（没有效果） |
| `ctrl.soft_box`、`ctrl.box_gate` / `gate_cull` | 早期尝试：出框按速度留余量、按离框距离调透明度 | 没有效果，保留以便复现 |
| 环境变量 `DS_TEST_POSE=own` | 诊断：测试帧直接用标注框的位姿 | 只做诊断，不用于任何报告的成绩 |

快速实验脚本：`scripts/run_fast.sh`（整段场景 15k；8k / 5k 的步数和时间点见"复现"）。

## 和最新方法对比（BézierGS ICCV 2025、SurfaceGS CVPR 2026 Findings）

- **同样的数据**：`other_methods/tsc2waymo.py` 把同一个场景转换成它们用的 Waymo 格式。图片和 drivestudio 用的逐像素一致（660×314），相机参数、雷达点、跟踪框也一致。
- **同样的设置**：用作者的官方配置，只改了数据路径、相机数量、帧范围和测试帧（`patch_bz.py`、`patch_bz2.py`）。
- **同样的考试和打分**：测试帧相同；`make_per_instance_from_renders.py` 生成的打分脚本和上面完全一样，只是图片从它们渲染的 PNG 读入。
- 每次开跑前对设置和数据做 19 项检查（`other_methods/check_run.py`）。

**场景 4，测试帧，逐车 PSNR**（42 / 48 张测试图都有结果的 201 个车辆画面）：

| 方法 | 迎面 | 中速 | 同向 | 全部车 |
|---|---|---|---|---|
| 原版 StreetGS 30k | 17.16 | 19.54 | 18.03 | 17.80 |
| **改进 StreetGS 5k** | **23.93** | **24.73** | 20.60 | **24.03** |
| 改进 StreetGS 8k | 23.41 | 24.30 | 20.75 | 23.57 |
| SurfaceGS（4 段 × 49 帧） | 22.08 | 19.27 | 21.90 | 20.99 |
| BézierGS（整段 196 帧） | 16.41 | 18.90 | **24.01** | 17.16 |

- 迎面车和中速车上，改进后的 StreetGS 最好。两个新方法只在**同向、几乎不动的车**上更好。
- **SurfaceGS**：196 帧在 24 GB 显存放不下，按作者的长度分 4 段、每段 49 帧，每个模型只需要记住 49 帧，这对它有利。
  有 2 段的最终渲染被我们自己的检查脚本提前打断，48 张测试图缺 6 张，所以上表只比所有方法都有的 201 个车辆画面。
- **BézierGS 这一行不能当作公平结论**：作者的配置每次只用 48–85 帧，我们给了整段 196 帧（约 500 m 高速），
  画面整体被拉成条纹，连训练帧也是（下图）。应该像 SurfaceGS 一样分段重跑。
- 每个方法各跑 1 次。

![BézierGS smear](assets/beziergs_smear.jpg)

*场景 4 第 32、144 帧（测试帧）。左：真实照片；中：BézierGS 整段 196 帧训练后的渲染，背景和车都被拉成条纹；右：它的动态车辆层。*

## 和 SplatAD 对比（CVPR 2025，同一段 81 帧）

> **更正（2026-12-03）**：这一节里 StreetGS 的分数都是在**数据集位姿、测试相机没有修正**的情况下测的，所以"官方 StreetGS 不如 SplatAD"不再是公平结论：
> 给官方 StreetGS 30k 补上测试相机修正后，整图 24.90 → 28.66、迎面车 17.64 → 22.23（SplatAD 30k 是 28.53 / 20.10）。
> SplatAD 是否有同样的问题没有检查，也没有用修正后的位姿重跑它。BézierGS / SurfaceGS 的对比同样用的是数据集位姿。下面保留原始记录。

SplatAD（Hess et al., CVPR 2025，代码 [neurad-studio](https://github.com/georghess/neurad-studio)）和 StreetGS 同属
"静态背景 + 跟着 3D 框走的车辆"，但它同时渲染相机和 LiDAR。neurad-studio 不支持 TruckScenes，所以写了数据接入（`other_methods/splatad/`）：

- **同样的数据**：`export_splatad.py` 导出场景 4 第 32–112 帧。图片就是 drivestudio 用的那些（同样缩放到 660×314，存成无损 PNG，
  真值像素完全一致）；相机位姿和 drivestudio 一致（最大差 1e-13）；时间用真实拍摄时间；6 个 LiDAR 各自保留原始扫描
  （传感器坐标系 + 每个点自己的时间偏移）；标注框用原始 2 Hz 关键帧，由 SplatAD 自己插值。
- **LiDAR 型号**：左右两个是 Hesai Pandar64（neurad-studio 已有）；顶部 3 个和后部 1 个没有现成参数，
  `fit_elev.py` 从点云里拟合出 64 线的俯仰角表（`lidar_tables.json`）。
- `truckscenes_dataparser.py` + `neurad_truckscenes.patch`（打到 neurad-studio 0d14d8e 上）。`check_splatad_data.py` 检查
  SplatAD 读进去之后的数据：LiDAR 投到相机是否对齐、框内点的比例、LiDAR 栅格化后的俯仰角范围、传感器速度。
- **同样的考试和打分**：测试帧相同（第 40–112 帧每 8 帧 1 帧，2 个相机共 20 张）。SplatAD 渲染成 PNG 后，用和 StreetGS
  完全一样的逐车打分（`make_scorer.py` 生成）。先用 StreetGS 自己的 PNG 渲染验证过：从 PNG 打分和直接从模型打分结果相同（22.90 = 22.90）；
  全图 PSNR（`fullimg_psnr.py`）和 drivestudio 自己的测试指标也一致（27.40 vs 27.405）。

**SplatAD 官方设置在这份数据上发散：原因和修复**
- 官方设置（云端 24 GB）初始化出 936 万个高斯点：每辆车最多可以有 200 万个种子点（6 个 LiDAR 的点合在一起，还镜像一份），
  高速场景 67 辆车，车辆点就有约 700 万，总数超过了 MCMC 的点数上限（500 万）。
- 约 6k 步开始发散：LiDAR 深度误差（中位数）1.0 → 68，训练 PSNR 26.9 → 17.4；8k 步的模型里 1% 的点被甩到 20 km 以外，56% 的点几乎透明。
- **单变量实验**：只把"每辆车的种子点上限"设为 5000（和 drivestudio 每辆车的上限 `instance_max_pts` 相同），其余全部官方：
  不再发散，验证 PSNR 在 2.5k / 5k / 7.5k 步 = 23.71 / 25.93 / 27.28（官方 23.71 / 23.67 / 18.25）。
- 这个上限是新加的开关 `max_num_seed_points_per_actor`，默认 -1 = 官方行为。下表的 SplatAD 都是"官方 + 这一个改动"。

**场景 4 第 32–112 帧，测试帧，逐车 PSNR**（20 张测试图里的 79 个车辆画面，所有方法同一批车）：

| 方法 | 训练步数 | 全图 PSNR | 迎面（57） | 中速（12） | 同向（10） | 全部车（79） |
|---|---|---|---|---|---|---|
| 原版 StreetGS（官方设置） | 30k | 24.90 | 17.64 | 20.71 | 18.03 | 18.29 |
| StreetGS，关掉"出框就删" | 15k | 26.68 | 19.96 | 22.92 | 19.87 | 20.59 |
| **改进 StreetGS**（关掉"出框就删"） | 5k | 27.40 | **22.90** | **24.79** | 21.31 | **23.30** |
| SplatAD（官方 + 每车种子点上限） | 8k | 26.99 | 19.87 | 21.39 | 26.45 | 20.30 |
| **SplatAD**（官方 + 每车种子点上限） | 30k | **28.53** | 20.10 | 21.79 | **27.57** | 20.57 |

- **官方对官方**：SplatAD 全面更好：全图 +3.6 dB，迎面车 +2.5 dB，同向车 +9.5 dB。
- **最好对最好**：全图和同向车 SplatAD 最好；**迎面车和中速车，改进后的 StreetGS 仍然最好**（迎面 22.90 vs 20.10）。迎面来车对两个方法都是最难的部分。
- StreetGS 训练越久越差（5k → 15k → 30k 各项都下降），SplatAD 不会（8k → 30k 全图 +1.5 dB，迎面车基本不变）。

**需要说明的地方**
- 只是一段 81 帧，迎面车共 21 辆、57 个画面；每个设置只跑了 1 次。SplatAD 8k 用同样设置重跑过一次：
  迎面车差 0.3 dB，同向车差 1.2 dB，全图差 0.3 dB（见下面的卷帘快门测试），比这更小的差别不能算数。
- StreetGS 5k 的步数是看场景 4 的测试分挑的（见"迎面来车"），对 StreetGS 有利。SplatAD 8k 是排查发散用的那次实验，不是调过的设置。
- 上表的 SplatAD 没有打开卷帘快门建模（`rolling_shutter_time=0`）。打开后的测试见下面：迎面车最多好 0.6 dB，上面的结论不变。
- 数据接入是我们自己写的，只做了上面的自查，没有和外部参考对照。
- 原始数据：`results/window_w32/`（每辆车的 CSV + 汇总 `compare_final.txt`）。

**卷帘快门测试**

SplatAD 可以对卷帘快门建模：一张图从上到下逐行曝光，每一行用自己的时刻去渲染。高速迎面来车可能因此被拍斜，
所以测试了打开后迎面车能不能变好。这些相机的读出时间没有公开，所以试了 0、15、30 ms 三个值。
- 只改数据接入里的 `rolling_shutter_time`，其余和上表的 SplatAD 8k 完全一样。每次开跑前用 `check_rs_run.py`
  对照基准的 config 做 19 项检查，包括代码没改、config 只差这一项、数据没变。
- 0 ms 用同样设置再跑一次，看重跑本身会差多少（噪声）。脚本是 `other_methods/splatad/queue_rs.sh`。

| 读出时间 | 全图 PSNR | 迎面（57） | 中速（12） | 同向（10） | 全部车（79） |
|---|---|---|---|---|---|
| 0（上表的 SplatAD 8k） | 26.99 | 19.87 | 21.39 | 26.45 | 20.30 |
| 0（同样设置重跑） | 26.69 | 20.15 | 21.80 | 25.28 | 20.60 |
| 15 ms | 26.83 | 20.43 | 22.23 | 25.29 | 20.91 |
| 30 ms | 26.88 | 20.60 | 21.42 | 25.36 | 20.86 |

- **噪声**：同样设置重跑，迎面车差 0.3 dB，同向车差 1.2 dB（同向车只有 10 个画面），全图差 0.3 dB。
- **迎面车**：随读出时间上升（两次 0 ms 平均 20.01 → 15 ms 20.43 → 30 ms 20.60），30 ms 比平均高约 0.6 dB，
  但只有噪声的两倍左右；逐车看，30 ms 只在 54% 的画面上更好（重跑的 0 ms 也有 53%）。
  所以**卷帘快门可能有一点帮助（不超过约 0.6 dB），但不能确定**。
- 全图和同向车没有变化（都在噪声范围内）。
- 打开后迎面车仍比改进 StreetGS 的 22.90 低 2.3 dB。所以卷帘快门**不是** SplatAD 在迎面车上差的主要原因。
- 可能的原因（没有验证）：卷帘快门主要让**横向移动**的物体变斜。迎面车主要沿视线方向靠近，在画面里横向移动不多，
  而且图片缩小到了 660×314。
- 原始数据：`results/window_w32/compare_rs.txt` 和 `splatad_8k_rs*_test.csv`。

## 算法改进：车辆点的密度控制（第 1、2 步都没有效果）

> **更正（2026-12-03）**：下面把 15k 比 5k 差解释为过拟合。后来发现主因是相机优化只作用于训练图（见"位姿修正"），关掉它之后 15k 和 5k 几乎一样。
> 所以这两步"没有效果"是因为它们针对的不是真正的原因。

目标：训练足够久让背景清楚，同时不误删少见快车的点。筛选都在场景 4 第 32–112 帧上做（`scripts/run_window.sh`），
有效的改法再回到整段场景确认；每次开跑前做 19 项检查（`scripts/preflight_check.py`）。
下面都是测试帧上迎面车的逐车 PSNR（57 个画面），原始数据在 `results/window_w32/`。

- **第 1 步（完成）：用"慢慢变淡"代替"重置透明度"，没有效果。** 只改车辆节点，按 Revising Densification
  （Rota Bulò et al., ECCV 2024，第 3.4–3.5 节）：每次加点后所有透明度减 0.001，删点门槛 0.005 不变；每次新增的点不超过现有的 5%
  （优先保留梯度大的），总数设上限（单纯关掉重置不可行：车辆点涨到 167 万，8 GB 显存放不下）。
  15k 步：20.00，基准 19.96（5k 是 22.90）。所以"重置透明度是主要原因"这个猜想**不成立**。
- **这一段上 15k 比 5k 差，是过拟合**：训练帧上的迎面车 15k 更好（28.65 vs 27.72），测试帧上更差。
- **损失在车辆节点的高斯点本身**：把 5k 和 15k 两个模型的部件互换后再打分：

  | 组合 | 迎面车 |
  |---|---|
  | 15k 模型 | 19.96 |
  | 15k 模型，换上 5k 的车辆位姿 | 20.39 |
  | 5k 模型，换上 15k 的车辆位姿 | 21.91 |
  | 15k 的背景 + 5k 的车辆节点 | 22.91 |
  | 5k 模型 | 22.90 |

  车辆位姿只占 0.4–1 dB，背景几乎没有影响。
- **第 2 步（完成）：DropGaussian 和加大轨迹平滑，都没有效果。** 只对车辆节点用 DropGaussian（Park et al., CVPR 2025，第 3.2 节）：
  训练时随机去掉一部分车辆高斯点（比例从 0 线性升到 0.2），其余的透明度按 1/(1−r) 放大，目的是减少少视角下的过拟合。
  另一组加大车辆轨迹平滑的权重（官方开关 `model.RigidNodes.reg.temporal_smooth_reg.trans.w`，0.01 → 0.1）。

  | 设置 | 迎面车 | 全图 PSNR |
  |---|---|---|
  | 15k 基准 | 19.96 | 26.68 |
  | 15k + DropGaussian | 19.98 | 26.59 |
  | 15k + 轨迹平滑 ×10 | 19.98 | 26.62 |
  | 5k 基准 | 22.90 | 27.40 |
  | 5k + DropGaussian | 22.78 | 27.40 |

  这两种通用的防过拟合办法都没有找回 15k 比 5k 少的 3 dB。到目前为止，在 StreetGS 上最有效的办法还是少训练（5k）。
  汇总：`results/window_w32/compare_step2.txt`。
- 文献里的其他候选：3DGS-MCMC（NeurIPS 2024，点不删、只搬家）；按"被看到的画面"评估点的贡献再删（BOGausS 2025）。

## 复现

```bash
# 1. drivestudio + 环境（WSL2 Ubuntu / Linux，CUDA GPU；脚本按 8 GB 显存调过）
git clone https://github.com/ziyc/drivestudio && bash scripts/install_drivestudio.sh && bash scripts/install_segformer.sh
# 2. 安装 TruckScenes 适配器
bash tools/install_addon.sh /path/to/drivestudio
# 3. 下载 TruckScenes mini（v1.2-mini，需在官网同意使用协议），pip install truckscenes-devkit
# 4. 预处理 → 天空/动态遮罩 → 训练 + 评估，可中断后重跑
TS_ROOT=/path/to/man-truckscenes DS=/path/to/drivestudio bash scripts/run_batch.sh 2 3 4 6
# 5. 汇总结果表
python tools/collect_results.py --runs <OUT_ROOT>/truckscenes --data data/truckscenes/processed_10Hz/mini \
    --scene_json /path/to/man-truckscenes/v1.2-mini/scene.json --out results
```

迎面来车实验（打补丁、快速训练、逐车打分、对比）：

```bash
bash tools/apply_patches.sh /path/to/drivestudio          # 所有开关默认关闭
cp tools/per_instance_metrics.py /path/to/drivestudio/tools/
# 整段场景，关掉出框就删，8k 步（加点/删点的时间点按比例缩短）
TAG=_nooob_8k DS=/path/to/drivestudio bash scripts/run_fast.sh 4 model.RigidNodes.ctrl.cull_out_of_bound=False \
  trainer.optim.num_iters=8000 trainer.gaussian_ctrl_general_cfg.stop_split_at=4000 \
  trainer.gaussian_ctrl_general_cfg.stop_screen_size_at=1000 model.RigidNodes.ctrl.stop_split_at=5000 \
  model.RigidNodes.ctrl.stop_screen_size_at=8000
# 5k：num_iters=5000，general stop_split_at=2500 / stop_screen_size_at=600，RigidNodes stop_split_at=3100 / stop_screen_size_at=5000
# 同一批车逐车对比（第一个为基准）
python tools/compare_pinst.py base=results/oncoming/s4_official_30k_test.csv new=<run>/per_instance_test.csv
```

SplatAD 对比（neurad-studio 0d14d8e，环境按它的 README 装好；`other_methods/splatad/` 里的 `.sh` 是本地用过的原样）：

```bash
cd /path/to/neurad-studio && git apply /path/to/other_methods/splatad/neurad_truckscenes.patch
cp /path/to/other_methods/splatad/truckscenes_dataparser.py nerfstudio/data/dataparsers/
# 只下载用到的 LiDAR 扫描（HTTP range，不用下载整个 sensordata 压缩包）；导出；拟合 4 个 LiDAR 的俯仰角表
python -I fetch_lidar_par.py <raw_root> 4 32 112
python -I export_splatad.py <raw_root> <drivestudio>/data/truckscenes/processed_10Hz/mini/004 <export> 4 32 112 8
python -I fit_elev.py <export> <export>/lidar_tables.json
ns-train splatad --pipeline.model.max-num-seed-points-per-actor 5000 truckscenes-data --data <export>
python render_splatad.py <run>/config.yml <renders>          # 测试帧 → <frame>_<cam>.png
# 在 drivestudio 里用同一套逐车打分（--cfg 用同一段 StreetGS 窗口实验的 config.yaml）
python make_scorer.py /path/to/drivestudio && cd /path/to/drivestudio && \
  python tools/per_instance_from_renders.py --cfg <window run>/config.yaml --renders <renders> --out splatad_test.csv --split test
# 卷帘快门测试：数据接入的参数放在最后，读出时间单位是秒（queue_rs.sh 依次跑 30 ms、15 ms、0 ms 重跑）
ns-train splatad --max-num-iterations 8001 --pipeline.model.max-num-seed-points-per-actor 5000 \
  truckscenes-data --data <export> --rolling-shutter-time 0.03
python check_rs_run.py <run>/config.yml <baseline run>/config.yml 0.03 /path/to/neurad-studio <export>   # 19 项检查
```

单场景约 1.5 小时（RTX 4060 8 GB；WSL 内存限制 6 GB + 8 GB swap）。实践中遇到的坑：
- drivestudio 训练结束后的"全片渲染"会把所有帧放在内存里，高速长场景会耗尽内存 → `run_batch.sh` 里关掉了 `render_full` / `render_novel`，测试指标不受影响。
- CUDA 11.7 不认识 sm_89（RTX 40 系）→ 用 `TORCH_CUDA_ARCH_LIST=8.6` 编译，可以在 sm_89 上运行。

## 目录

```
addon/datasets/truckscenes/   预处理 + 数据加载（复制进 drivestudio/datasets/）
addon/configs/datasets/truckscenes/   2 相机 / 4 相机配置
addon/patches/   对 drivestudio 的改动（密度控制开关，默认关闭）
tools/   安装适配器、打补丁、注册数据集、逐车打分与对比、结果汇总、测试帧导出
scripts/ 环境安装、批量运行、快速实验、开跑前 19 项检查
other_methods/   BézierGS / SurfaceGS 对比：数据转换、加载补丁、运行与打分脚本（云端 GPU 上用过的原样）
other_methods/splatad/   SplatAD：TruckScenes 数据导出、neurad-studio 数据接入 + 补丁、LiDAR 俯仰角表、渲染与打分、卷帘快门测试
pose_fix/ 激光雷达位姿修正、坐标轴修正、相机优化诊断、nuScenes 时间偏移（2026-12-03）
results/ 结果表（csv / md）；results/oncoming/ 每辆车的测试帧成绩（上面各表的原始数据）；results/pose_fix/ 位姿修正的逐车成绩和检验输出
results/window_w32/   场景 4 第 32–112 帧：SplatAD 对比、卷帘快门测试、算法改进各步的逐车成绩
assets/  动图与对比图
```

## 致谢与许可

- 方法与训练框架：[drivestudio](https://github.com/ziyc/drivestudio)（MIT, © 2024 Ziyu Chen），
  Street Gaussians（Yan et al., ECCV 2024）。本仓库只包含适配代码、脚本和对 drivestudio 的补丁（diff），不包含 drivestudio 源码。
- 对比方法：[BézierGS](https://github.com/LogosIntelligenceLab/BezierGS)（ICCV 2025，MIT）、
  [SurfaceGS](https://github.com/fdge111/SurfaceGS)（CVPR 2026 Findings）、
  SplatAD（Hess et al., CVPR 2025；[neurad-studio](https://github.com/georghess/neurad-studio)，Apache-2.0）。
  本仓库只包含我们的转换和加载补丁、数据接入代码，不包含它们的源码。
- 密度控制的思路来自 Revising Densification in Gaussian Splatting（Rota Bulò et al., ECCV 2024）和
  3D Gaussian Splatting as Markov Chain Monte Carlo（Kheradmand et al., NeurIPS 2024）、DropGaussian（Park et al., CVPR 2025）。
- 数据：[MAN TruckScenes](https://arxiv.org/abs/2407.07462)，CC BY-NC-SA 4.0（仅限非商业用途）。
  本仓库不包含原始数据；`assets/` 中的图像来源于该数据集及基于其训练的渲染结果，按同一许可（CC BY-NC-SA 4.0）提供。
- nuScenes：Caesar et al., CVPR 2020（[nuscenes.org](https://www.nuscenes.org/)，Motional）。`assets/compare_nuscenes_*.jpg` 中的画面裁剪来源于该数据集及基于其训练的渲染结果，
  仅用于非商业的研究展示，权利归原数据集所有，使用请遵守其条款；不适用本仓库代码的 MIT 许可。
- 本仓库代码：MIT（见 [LICENSE](LICENSE)）。
