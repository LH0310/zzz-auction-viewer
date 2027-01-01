# 离线验证

在 Windows 上运行 `AuctionViewer-v1.2.0-win-x64.exe --check` 可检查识别资源、图鉴、格盘、三个场次的估值和悬浮窗渲染。自检不连接游戏。

## 富豪场历史箱

程序逐箱检查图鉴编号、尺寸、位置重叠和总价。自检应显示 `Historical boxes OK: 4764`。测试覆盖场次隔离、历史截止时间、候选冲突、证据不足和没有常规估值时的处理。

历史箱匹配依赖屏幕识别结果。相似布局可能有不同货值。离线自检无法验证在线识别效果、未来命中率或实际收益。

## 源码校验

在源码目录运行 `python packaging/shared_core.py` 可核对随包文件清单和摘要。Windows 打包时会再次校验归档。

## 源码测试

回归测试集中在 `tests/`。按 README 准备好默认运行资源后，在仓库根目录用同一个 Python 环境运行以下命令。

```sh
python -m pip install pytest
python -m pytest -q tests
```

单独检查窗口连接可运行 `python -m pytest -q tests/test_connection.py`。实际窗口捕获测试需要 Windows 桌面。CUDA 格盘测试默认检查 CPU 路径，设置环境变量 `AUCTION_BOARD_GPU=1` 后会要求可用的 NVIDIA 设备和 CUDA 服务。
