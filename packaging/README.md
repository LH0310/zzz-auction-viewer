# Windows x64 离线构建

在空的 Windows 构建目录使用 runtime.ps1 指定并校验的 Astral Python 3.12.16 发行包，解压为 python 目录。不要使用日常开发环境。准备只含 wheels.sha256 中所列且已校验的 wheels 目录。安装后使用 runtime_zip.py 生成运行时，保留依赖的许可文件，排除安装脚本、pip、字节码和无需的视频解码组件。

```bat
python\python.exe -I -B -m pip install --no-compile --no-index --find-links wheels -r requirements.txt
python\python.exe -I -B -m pip check
python\python.exe -I -B runtime_zip.py
```

在源码仓库使用 Python 3 和 Go 构建。build.py 只打包已提交的 HEAD。传入运行时 ZIP、[GEOS 3.14.1 对应源码](https://download.osgeo.org/geos/geos-3.14.1.tar.bz2)和输出路径。用新目录和中文路径运行自检。

```sh
python packaging/build.py runtime.zip geos-3.14.1.tar.bz2 "AuctionViewer-$(python app/viewer_version.py)-win-x64.exe"
```

版本来自已提交的 app/viewer_version.py。BUILD 标识内部构建。PUBLIC_VERSION 为 None 时文件名带 dev-，仅供本地测试。正式发布使用 v主.次.补丁，标签与下载文件名使用同一版本。源码包用 git archive 从同一提交生成，以便写入诊断所用的 Git 提交号。

## 随附声明

- 启动器包含 Go 标准库，见 Go.txt。Python 及其第三方声明位于 runtime/LICENSE.txt、runtime/tcl、runtime/Lib/site-packages 内各包的许可证、METADATA 和 ThirdPartyNotices 文件。wheel 名和摘要见 wheels.sha256。
- RapidOCR 代码归 RapidOCR 作者所有。PP-OCRv4 检测和识别模型、移动方向分类器由 RapidOCR 项目转换为 ONNX，模型权利归百度和相应 PaddleOCR 权利人，按 Apache-2.0 提供。本项目未修改模型。详见 Apache-2.0.txt、RapidOCR-models.md。
- Shapely 使用动态链接的 GEOS 3.14.1。离线包 packaging 目录附有对应源码，许可见 shapely 的 LICENSE_GEOS。可以替换运行目录 shapely.libs 下的兼容动态库，允许为调试相关修改进行必要的逆向工程。
- 可执行文件解压到用户选择的位置，训练数据与设置跟随该位置。可用 --install-dir 指定安装父目录，--choose 重新选择。--install-only 完成安装和迁移后退出。单独 --check 不迁移或切换位置，沿用已记住的位置或原默认位置，不写系统 PATH、计划任务或开机启动项。运行时和模型数据仅随默认版提供。第三方许可证不授予游戏相关权利。
