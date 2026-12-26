# HighwayEnv 仿真依赖

本目录保留 [Farama HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) 的环境源码，沿用 [MIT 许可](#mit-许可)。本工程使用其道路、车辆动力学、碰撞检测和渲染功能。

| 目录 | 内容 |
| --- | --- |
| [highway_env/](highway_env/) | [道路步进与碰撞](highway_env/road/road.py) · [车辆运动学](highway_env/vehicle/kinematics.py) · [项目中的闭环调用](../hierarchical_world_model/src/highway.py) |

本工程的交通演化入口在 [hierarchical_world_model](../hierarchical_world_model/README.md)，[ADS 闭环环境](../ads/common/environment.py)负责连接策略与仿真。物理步长为 0.04 s（25 Hz），策略决策频率取决于模型和实验协议。highD 的[后端核验](../results/hierarchical_world_model/highD/bridge/README.md)说明了上游道路步进与项目控制器的分工。

使用现有 `tread` 环境。上游 API 和环境示例见[官方文档](https://highway-env.farama.org/)，依赖声明见 [pyproject.toml](pyproject.toml)。

道路和车辆执行由项目的世界模型及 ADS 测试覆盖。上游论文引用信息见 [CITATION.cff](CITATION.cff)。

## MIT 许可

```text
MIT License

Copyright (c) 2018 Edouard Leurent

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
