# So sánh STOP_FAILS = 8 với thử đến hết giờ

- Đo ngày 16/12/2026 trên 20 đề đầu của bộ 30 đề benchmark, giới hạn 120 s mỗi đề, GPU RTX 4060 Laptop.
- `STOP_FAILS`: số lần thử hỏng ở bộ n+1 trước khi dừng.
- Mỗi đề chạy một lần đến hết giờ; kết quả của mức 8 được ghi tại thời điểm hỏng lần thứ 8 trong chính lần chạy đó.

## Tổng hợp

| Chỉ số | Dừng ở 8 | Thử đến hết giờ |
|---|---|---|
| Tổng số bộ (20 đề) | 379 | 386 |
| Thời gian trung bình mỗi đề (s) | 22,4 | 114,4 |
| Lời giải hợp lệ | | 20/20 |

**7/20 đề được thêm bộ, tổng cộng thêm 7 bộ.**

## Các mức dừng

| STOP_FAILS | Số đề được thêm bộ |
|---|---|
| 15 | 3 |
| 20 | 3 |
| 30 | 5 |
| 40 | 7 |

Số đề theo mức được suy ra từ số lần hỏng trước khi thành công. Với mức 40, đề không tăng được sẽ dừng trung bình ở khoảng giây 76 (từ 43 đến 113); đây là ước tính, chưa chạy thật.

## Chi tiết từng đề

| Đề | n (dừng 8) | n (hết giờ) | Giây (dừng 8) | Giây (hết giờ) | Lọt ở lần thử thứ |
|---|---|---|---|---|---|
| 120 | 16 | 16 | 23,5 | 114,4 | - |
| 460 | 18 | 18 | 15,7 | 114,1 | - |
| 667 | 36 | 36 | 34,8 | 111,4 | - |
| 399 | 13 | 13 | 16,6 | 114,7 | - |
| 785 | 11 | **12** | 17,9 | 114,7 | 25 |
| 2 | 27 | **28** | 26,1 | 113,8 | 37 |
| 605 | 18 | **19** | 14,9 | 115,6 | 15 |
| 297 | 16 | **17** | 12,7 | 116,0 | 10 |
| 205 | 20 | 20 | 25,7 | 112,8 | - |
| 851 | 16 | 16 | 23,1 | 114,2 | - |
| 687 | 21 | 21 | 18,8 | 114,5 | - |
| 505 | 17 | **18** | 13,8 | 114,4 | 37 |
| 249 | 14 | 14 | 20,9 | 114,3 | - |
| 115 | 5 | 5 | 16,5 | 117,0 | - |
| 305 | 19 | 19 | 23,9 | 113,9 | - |
| 424 | 28 | 28 | 33,7 | 112,6 | - |
| 846 | 34 | **35** | 41,5 | 115,9 | 28 |
| 79 | 13 | **14** | 20,6 | 115,2 | 10 |
| 229 | 28 | 28 | 29,0 | 113,8 | - |
| 11 | 9 | 9 | 18,3 | 114,8 | - |

## Kết luận

- Dừng ở 8 là hơi sớm: thử thêm lấy được thêm bộ ở một phần đáng kể số đề.
- Mức 40 giữ được toàn bộ số bộ tăng thêm trong 20 đề này và đỡ thời gian hơn chạy đến hết giờ.
- Đề 846 chỉ lọt ở sát giới hạn giờ; máy chậm hơn có thể không kịp.
- Mới đo 20/30 đề, mỗi đề một lần chạy.
