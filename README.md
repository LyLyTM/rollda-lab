# rollda-lab

Census exact cho câu hỏi: lọc dữ liệu bằng cửa sổ trượt hữu hạn (chỉ
giữ W frame gần nhất, sửa được lịch sử trong cửa sổ) lệch khỏi lọc đầy
đủ bao nhiêu — và sửa lịch sử đáng giá ở đâu?

Điểm xuất phát là abstract của Weibin Chen, Taos Transue, Bohan Chen,
Hong Zhang, Bao Wang và So Takao, *Sequential Data Assimilation using
Rolling Diffusion Models with Editable History* (arXiv:2612.37501, nộp
22/12/2026): Rolling Diffusion Data Assimilation (RDA) dự báo bằng mô
hình diffusion trượt, đồng hoá quan sát tuần tự bằng cách dẫn dắt quá
trình khử nhiễu, và kiến trúc editable-history sửa frame quá khứ khi
quan sát mới đến; bản lý tưởng hoá exact conditional denoising có
limiting window posterior và chặn lệch so với full filtering dưới
strong mixing; tác giả báo ngang/vượt classical và ML filtering nhất
là khi quan sát thưa/phi tuyến (khẳng định của tác giả).

Lab này **chỉ đọc abstract**, không tái lập RDA hay thực nghiệm của tác
giả. Thay vào đó lab tự định nghĩa mô hình rời rạc tường minh, tính
exact bằng `Fraction`, thư viện chuẩn thuần:

- HMM 4 trạng thái vòng: ở yên xác suất 3/4, tiến một bước 1/4; tham
  số trộn `eps` pha mỗi hàng chuyển về đều,
  `P = (1-eps)·P0 + eps·U` (strong mixing tăng theo `eps`).
- Quan sát: `parity` (`y = x mod 2`, lật xác suất `q` — many-to-one,
  phi tuyến), `alarm` (`y = 1{x=3}`, lật `q` — sự kiện hiếm), `exact`
  (`y = x` xác suất `1-q`); có thể thưa (mỗi `k` bước một quan sát).
- So sánh: posterior lọc đầy đủ tại `T`; posterior cửa sổ khởi động
  lại từ prior cho trước tại `T-W` chỉ dùng quan sát trong cửa sổ;
  editable history là posterior smoother của frame quá khứ so với ước
  lượng filter tại thời điểm đó và so với window smoother chỉ sửa
  được frame còn trong cửa sổ. Census mọi chuỗi quan sát, trọng số
  đúng xác suất của chuỗi dưới mô hình.

## Phát hiện chính (benchmark 8 bảng, chạy ~47 giây)

- **Cửa sổ quên nhanh hơn chặn mixing cổ điển rất nhiều.** Hệ số
  Dobrushin ở `eps=0` bằng 1 (hai trạng thái đối diện có support rời
  nhau — chặn co rút vô ích), vậy mà TV kỳ vọng cửa sổ–đầy đủ với quan
  sát parity `q=0,1` giảm 7,200% (W=1) → 1,444% (W=2) → 0,283% (W=3)
  → 0,011% (W=5), tỉ lệ co ~0,20 mỗi frame thêm. Quan sát informative
  tự nó xoá lịch sử; mixing chỉ tăng tốc thêm (`eps=0,9`: W=1 đã
  0,720%). Cửa sổ W=3 đủ cho TV < 1% ở mọi `eps ≤ 0,1`, W=4 cho
  < 0,1% — giữ 4/12 frame.
- **Limiting window posterior là plateau exact, không phải tiệm cận
  chậm.** Cố định W, TV kỳ vọng không đổi *chính xác* theo T (W=1:
  81/1250 = 6,480% ở mọi T=5..10; W=2: 6561/573160; W=3:
  0,199%) — trong mô hình này cửa sổ đạt giới hạn của nó ngay, phần
  lệch còn lại là giá cố định của việc quên, không tích luỹ theo thời
  gian chạy.
- **Loại quan sát quyết định độ dài cửa sổ cần thiết, và TV nhỏ không
  đồng nghĩa chính xác.** W=3: parity `q=0,1` lệch 0,199%, exact
  `q=0,1` lệch 0,824%, alarm `q=0,1` lệch 6,487% (sự kiện hiếm để lại
  mơ hồ many-to-one mà lịch sử dài mới gỡ được). Alarm nhiễu hơn
  (`q=0,3`) lại lệch *ít* hơn (4,796%) vì cả hai posterior cùng mờ —
  đo độ lệch so với full filtering không thay được đo độ chính xác.
- **Prior khởi động lại ở mép cửa sổ là điểm yếu nhất — nếu nó lệch.**
  Restart đều: W=5 lệch 0,006%. Restart chắc chắn `x=0`: W=5 vẫn lệch
  17,789%, co chỉ ~0,81 mỗi frame, vì quan sát parity không phân biệt
  được `x` với `x+2` nên bất đối xứng của prior không bị quan sát xoá,
  chỉ mixing `eps` bào mòn dần. Cửa sổ trượt cần mang theo tóm tắt
  posterior ở mép, không được đặt lại prior tuỳ tiện.
- **Sửa lịch sử đáng giá nhất ngay trước một quan sát thưa.** Quan sát
  mỗi 3 bước: frame ngay trước quan sát (lag=1) được sửa TV 17,527%,
  khối lượng trạng thái thật 25,657% → 28,739%, MAP 29,050% →
  34,000%; frame vừa có quan sát (lag=3) gần như không đổi (1,310%).
  Quan sát alarm dày: sửa TV 11–15%, MAP tăng 2,0–4,4 điểm theo lag.
  Parity dày: khối lượng thật tăng 41,478% → 42,047% nhưng MAP đứng
  yên 45,000% — đối xứng `x`/`x+2` làm argmax tuỳ tiện, sửa lịch sử
  không phá được đối xứng của quan sát.
- **Frame ở đúng mép cửa sổ tệ hơn frame đã rời cửa sổ.** Window
  smoother W=4: frame lag=2 lệch smoother đầy đủ 1,069%, nhưng frame
  lag=4 (đúng mép, prior đặt lại đều, không còn quá khứ) lệch
  34,661% — trong khi frame lag=6 đã rời cửa sổ, giữ nguyên ước lượng
  filter cũ, chỉ lệch 6,150%. Editable history ngây thơ *làm hỏng*
  frame mép; muốn sửa lịch sử phải neo mép cửa sổ bằng posterior
  filter mang theo, hoặc đóng băng frame trước khi nó chạm mép.
- **Quan sát thưa không đơn điệu theo W do căn chỉnh pha.** T=12,
  quan sát mỗi 4 bước: W=2 và W=4 cùng lệch 0,590% (cửa sổ dài hơn
  không chứa thêm quan sát nào), W=6 tụt 0,009%. Độ dài cửa sổ tính
  bằng frame là thước đo sai khi quan sát thưa — phải tính bằng số
  quan sát chứa trong cửa sổ.

## Chạy

```bash
python3 -m benchmarks.bench        # 8 bảng
python3 -m unittest discover -s tests -v
```

## English summary

Exact census of rolling-window data assimilation on a 4-state HMM
(stay 3/4, advance 1/4, mixing parameter eps; parity/alarm/exact
observations, possibly sparse), inspired by the abstract of
arXiv:2612.37501 (RDA) without reproducing it. Window-vs-full filtering
TV decays by ~0.20 per extra frame even at eps=0 where the Dobrushin
coefficient is 1; fixed-W TV is an exact plateau in T (W=1: 6.480%);
rare-event alarm observations need far longer windows than parity
(W=3: 6.487% vs 0.199%); a peaked restart prior persists because parity
observations cannot break the x/x+2 symmetry (W=5: 17.789% vs 0.006%
for uniform restart); history revision pays most for the frame just
before a sparse observation (TV 17.527%, MAP +4.95 points); and the
frame exactly at the window edge is far worse (34.661%) than a frame
that already left the window with its frozen filter estimate (6.150%).
All arithmetic is exact (`Fraction`), standard library only.

## Giấy phép

MIT.
