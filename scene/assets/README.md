# scene/assets

本目录存放 `scene/factory_decor.xml` 使用的 2D 纹理（全部为本组自行生成，无第三方版权素材）：

| 文件 | 用途 |
|---|---|
| `wall_panel.png` | 浅灰工业墙板平铺纹理 |
| `hazard_stripe.png` | 地面工位警示黄黑斜纹 |
| `sign_a1_cell.png` | 西墙主标识「A1 智能上料单元」 |
| `sign_conveyor.png` | 北墙背景输送线标识 |
| `sign_rack.png` | 原料架前缘小标识 |
| `sign_bench.png` | 检测上料台前缘标识 |
| `generate_assets.py` | 以上 PNG 的可复现生成脚本（Pillow；优先使用 Windows 微软雅黑，缺失时回退 DejaVu Sans） |

重新生成（WSL/Linux）：

```bash
python scene/assets/generate_assets.py
```

注意：MuJoCo 对 box 的 2D 纹理默认按 z-facing 面做 cube mapping，薄盒子的侧面会只采样到纹理的一条窄带。因此墙面、标识牌和地面警示条均使用 `geom type="plane"` + `xyaxes` 显式指定局部 x/y 轴，确保整幅标识正读且不拉伸。
