# scene/assets

本目录存放 `scene/factory_decor.xml` 与主场景使用的 2D 纹理（全部由 `generate_assets.py` 自生成，无第三方素材）：

| 文件 | 用途 |
|---|---|
| `floor_epoxy.png` | 明亮哑光工业环氧/混凝土地坪（含伸缩缝网格） |
| `wall_panel.png` | 浅灰工业夹芯墙板平铺纹理 |
| `carton_box.png` | 瓦楞纸箱牛皮纸纹理（含封箱胶带与白色物流条码签） |
| `pallet_wood.png` | 木托盘板材拼缝与钉点纹理 |
| `bench_top.png` | 工业工作台防静电复合木纹台面 |
| `conveyor_belt.png` | 深灰防滑筋条输送带纹理 |
| `hazard_stripe.png` | 克制警示斜纹（装卸区边沿） |
| `sign_rack.png` / `sign_rack_02..04.png` | 4 联双面取箱货架极简库位牌（`R-01` ~ `R-04`） |
| `sign_bench.png` / `sign_bench_02.png` | 2 处放箱目标工位极简铭牌（`ST-01` / `ST-02`） |
| `generate_assets.py` | 以上 PNG 的可复现生成脚本（Pillow） |

重新生成（WSL/Linux）：

```bash
python scene/assets/generate_assets.py
```
