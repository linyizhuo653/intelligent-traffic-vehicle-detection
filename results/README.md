
## 9. Video Performance Evaluation

The system was evaluated on a short traffic video.

| Metric | Result |
|---|---:|
| Total frames | 689 |
| Video duration | 22.99 s |
| Original frame rate | 29.97 FPS |
| Processing time | 68.63 s |
| Processing speed | 10.04 FPS |
| Real-time factor | 0.34x |
| Manual vehicle count | 7 |
| Predicted vehicle count | 7 |
| Absolute counting error | 0 |
| Relative counting error | 0% |
| Counting agreement | 100% |

Manual verification confirmed that seven cars crossed
the counting line, matching the system's predicted count.

The system achieved zero relative counting error on this
test video. However, further evaluation on larger and more
diverse datasets is required to assess its robustness
and generalization capability.

The benchmark measures offline video processing performance
and excludes Streamlit interface update overhead.
