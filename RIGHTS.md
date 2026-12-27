# 资源来源与授权风险

**未获得游戏运营方对实时助手的明确授权。使用、传播可能带来账号和协议风险。**

| 对象 | 来源 | 适用范围 |
| --- | --- | --- |
| 实时看屏和建议 | [国服游戏协议](https://webstatic.mihoyo.com/nap/event/puzzle/pz_96sslqhR_A/index.html?game_biz=nap_cn)涉及未经授权第三方程序的制作、使用、发布和传播，第三方软件定义涉及游戏优势。第二十六条另涉及游戏画面。 | 未找到针对只读、免费或开源工具的明确豁免。 |
| 物品图鉴及识别特征 | [CHanGO / MatthewHA233](https://github.com/MatthewHA233/zzz-auction#许可证和声明) 的代码为 GPL-3.0，其 [NOTICE](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE) 明确排除游戏素材和数据，另列 DUKE 图鉴及类型图标来源。 | 上游代码许可不涵盖游戏素材。 |
| 物品和线索表 | [ZenlessData 版本记录](https://git.mero.moe/dimbreath/ZenlessData/src/commit/ef3976edca6e7ede665a931085f2743ce65bf873) 的再分发权限未能确认。 | 图鉴和文字的相关权利归原权利人所有。 |
| 场次统计 | [LLsetnow 对局数据](https://github.com/LLsetnow/ZZZ-Auction-Sim/tree/2621458e60dea962b81f56ac6e91e303cb6f4a81/data) 所在版本根目录和 data 目录未发现明确许可证。新贵和富豪场的默认版使用统计参数与分箱结果。 | 代码许可不涵盖第三方数据。 |
| 画面和训练产物 | regions 含固定界面局部，vectors 含头像描述和品类模板，其他文件含图标匹配、识别权重和场次先验。 | 特征、模板和模型的权利范围与源代码不同。 |

## 藏品识别来源与版权

《绝区零》（Zenless Zone Zero）及游戏内藏品名称、图片、图标和相关游戏内容的权利归米哈游（miHoYo / HoYoverse）及相应权利人所有。本项目为非官方工具，与游戏运营方无隶属关系。

图鉴资料来源见 [CHanGO / MatthewHA233 的 ZZZ 拍卖助手](https://github.com/MatthewHA233/zzz-auction) 及其 [NOTICE](https://github.com/MatthewHA233/zzz-auction/blob/main/NOTICE)。该项目注明图鉴来自 [DUKE 绝区零工具站](https://dukezzz.com/) 的[拍卖图鉴目录](https://github.com/dotty77/dukezzz-pages-test/tree/codex/pages-test/docs/assets/auction)。感谢上述项目整理资料。

| 默认安装中的文件 | 用途与来源 |
| --- | --- |
| `trained/names.json` | 355 件藏品的名称，按图鉴编号排列。 |
| `trained/fingerprints.npz`、`trained/items23.npz` | 两组图标数值特征，用于实时识别和结算核对。 |
| `trained/s_catalog.npz`、`trained/z_catalog.npz` | 项目从游戏图鉴画面提取的 S、Z 级多姿态匹配特征。 |
| `trained/z_poses.npz` | 项目从已复核的游戏画面提取的 Z 级补充姿态特征。 |

以上文件不包含藏品原图。本项目代码许可证不涵盖游戏素材和图鉴数据。来源标注不代表权利人授权，名称和派生特征的再分发许可仍待确认。

## 运行资源与依赖

默认版资源见 trained.sha256。完整安装资源见 assets.sha256。默认版包含 regions.npz（游戏录像的固定界面局部及零币字形）、vectors.npz（头像描述与品类模板）、cells.npz 和 edges.npz（格盘备用模型）。固定界面参考取自 BV1nmkXzgEvE 等研究素材。游戏内容及录像权利归各自权利人，尚未确认上述材料的公开再分发许可。原生 CPU 和 CUDA 的对应源码位于 rust 与 cuda，估值权重内核为 trained/weight.ptx。离线 EXE 包含解释器与依赖，见[随附声明](packaging/README.md)。源码版由安装器从包索引安装。依赖许可可查 [NumPy](https://pypi.org/project/numpy/)、[OpenCV](https://pypi.org/project/opencv-python/)、[RapidOCR](https://pypi.org/project/rapidocr-onnxruntime/)、[ONNX Runtime](https://pypi.org/project/onnxruntime/)、[Windows Capture](https://pypi.org/project/windows-capture/) 和 [Pillow](https://pypi.org/project/pillow/)。若改为捆绑依赖，需另核查轮子、OCR 模型、传递依赖和随附声明。

## 代码许可范围

本仓库中 LH0310 有权授权的自研程序代码及其对应的编译产物采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)，包括 v136、v138 和 v139 发布包中的相应代码。许可标识为 `LicenseRef-MITNC-1.0`。文本取自[上游模板](https://github.com/the-shop/mitnc)，仅替换版权署名。

除第 2 条列出的排除主体外，使用者可以依许可修改、商用和分发代码。分发时请附上完整 LICENSE，衍生作品须保留第 2 条的限制。独立用户为自身、与 Anthropic 无关的目的选择工具时，适用第 2(c) 条。具体条件以英文许可原文为准。

这项授权不涵盖随包提供的模型权重、统计先验、游戏素材、图鉴数据或第三方组件。第三方组件沿用各自许可。未明确授权的内容不因与代码一同发布而获得额外授权。

## 统计模型与历史箱

统计模型包含分场次的数值分布、品质件数组合、分箱统计和拟合系数。格盘网络由本项目训练。识别模型还使用 355 件藏品的品质、品类、尺寸和价格数据。

富豪场的 `app/wealthy-boxes.json` 汇总了自采、社群分享及公开视频中的结算观察。文件包含场次、统一截止时间、总价、格位、尺寸和候选图鉴编号，不含玩家标识、逐局时间、截图或原始日志。代码许可不涵盖原始资料和游戏素材。

源码版按需下载 [Astral CPython Windows 构建](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215)，安装器核对固定摘要。
