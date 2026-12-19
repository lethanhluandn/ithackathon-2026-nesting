# Công thức toán và ví dụ tính tay: biến đổi Fourier nhanh (FFT) và đa giác cấm đặt (NFP)

Tài liệu tổng hợp theo `Proposal.pdf`. Số liệu ví dụ lấy từ đề thật `ITHackathon/train/set_000036.json`.

- FFT = Fast Fourier Transform, biến đổi Fourier nhanh (phương pháp A).
- NFP = No-Fit Polygon, đa giác cấm đặt (phương pháp B).

Các ví dụ FFT được tính lại bằng NumPy trên bộ xử lý trung tâm, chỉ xét góc 0°. Đây là minh họa công thức, không phải một lần chạy bộ giải trên card đồ họa.

---

## 0. Bài toán

Tấm vải $L \times W = 6000 \times 1500$ mm. Xếp được nhiều bộ nhất, mảnh được xoay tự do, không lật, cách nhau ít nhất $g = 1$ mm.

### Cận trên số bộ (công thức 1)

$$n_{max}=\left\lfloor \frac{LW}{A_{bộ}} \right\rfloor$$

### Phần vải thừa và hiệu suất

$$W_A = LW - n\,A_{bộ}, \qquad u=\frac{n\,A_{bộ}}{LW}$$

### Ví dụ: đề `set_000036`

Đề có 15 loại mảnh, 37 mảnh mỗi bộ. Diện tích đa giác tính bằng công thức dây giày:

$$A=\tfrac12\Big|\sum_i (x_i y_{i+1}-x_{i+1}y_i)\Big|$$

Một số mảnh:

| Mảnh | Số lượng | Diện tích 1 mảnh (mm²) | Khung bao (mm) |
|---|---|---|---|
| piece12 | 1 | 45 110,7 | 379,35 × 179,54 |
| piece13 | 4 | 8 748,0 | 166,01 × 61,01 |
| piece6 | 4 | 885,6 | 30,46 × 32,24 |
| piece2 (hình thoi) | 2 | 170,6 | 18,13 × 18,82 |

- $A_{bộ} = 311\,471{,}4$ mm²
- $n_{max}=\lfloor 9\,000\,000 / 311\,471{,}4 \rfloor = \lfloor 28{,}895 \rfloor = 28$ bộ
- Lời giải thực tế đạt $n=24$ (Hình 16 của Proposal):
  - $u = 24 \times 311\,471{,}4 / 9\,000\,000 = 83{,}06\%$
  - $W_A = 9\,000\,000 - 7\,475\,314 = 1\,524\,686$ mm²

### Tiết kiệm vải khi tăng hiệu suất

$$\text{tiết kiệm} = 1-\frac{u_0}{u_1}$$

Ví dụ giả định $u_0=80{,}3\%$, $u_1=81{,}3\%$: tiết kiệm $1{,}23\%$, tức khoảng 1 230 m trên 100 000 m vải.

---

# Phần A. Lưới ô và biến đổi Fourier nhanh

## A1. Nới viền (công thức 2)

$$Q_d = Q \oplus B(0,d)=\{z:\ \mathrm{dist}(z,Q)\le d\},\qquad d = 1{,}002 \text{ mm}$$

Với đa giác lồi, diện tích sau khi nới (nối góc tròn) là:

$$|Q_d| = |Q| + P\,d + \pi d^2 \qquad (P: \text{chu vi})$$

**Ví dụ piece6:** $|Q| = 885{,}6$, $P = 116{,}2$ mm.

$$|Q_d| = 885{,}6 + 116{,}2\times1{,}002 + \pi\times1{,}002^2 = 1005{,}2 \text{ mm}^2$$

Thư viện Shapely cho 1005,18 mm², khớp.

## A2. Rời rạc hóa thành lưới

Ô $h = 3$ mm:

$$\text{số cột}=\lceil L/h\rceil+1 = 2001,\qquad \text{số hàng}=\lceil W/h\rceil+1=501$$

Chương trình đệm lên lũy thừa của 2: **2048 × 512 = 1 048 576 ô**.

Bảng tấm vải $O[x,y]\in\{0,1\}$, mặt nạ mảnh $M_\theta[x,y]\in\{0,1\}$.

## A3. Đếm số ô bị đè (công thức 3)

Định nghĩa trực tiếp:

$$C_\theta(u,v)=\sum_{x,y} O(u+x,\,v+y)\,M_\theta(x,y)$$

Tính bằng biến đổi Fourier nhanh:

$$C_\theta=\mathcal F^{-1}\Big[\mathcal F[O]\cdot\overline{\mathcal F[M_\theta]}\Big]$$

Vị trí $(u,v)$ đặt được khi $C_\theta(u,v)<0{,}5$.

Biến đổi Fourier rời rạc $N$ điểm:

$$F[k]=\sum_{n=0}^{N-1}f[n]\,e^{-2\pi i kn/N},\qquad f[n]=\frac1N\sum_{k=0}^{N-1}F[k]\,e^{2\pi i kn/N}$$

### Ví dụ tính tay (một chiều, 4 ô)

Vải $O=[1,1,0,0]$ (2 ô đầu đã chiếm). Mảnh dài 2 ô: $M=[1,1,0,0]$.

| Bước | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| $\mathcal F[O]$ | 2 | 1−i | 0 | 1+i |
| $\overline{\mathcal F[M]}$ | 2 | 1+i | 0 | 1−i |
| Tích | 4 | 2 | 0 | 2 |

Biến đổi ngược:

- $C(0)=(4+2+0+2)/4=2$: đè 2 ô.
- $C(1)=(4+2i+0-2i)/4=1$: đè 1 ô.
- $C(2)=(4-2+0-2)/4=0$: **đặt được**.
- $C(3)=(4-2i+0+2i)/4=1$: đè 1 ô (phép tính vòng, quấn về đầu bảng).

Vì phép tính quấn vòng nên chương trình chỉ nhận $u \le$ (số cột) − (bề rộng mặt nạ).

### Vì sao nhanh hơn thử từng chỗ (ước lượng bậc độ lớn)

Đặt piece13 (mặt nạ 1017 ô) trên khoảng 924 nghìn vị trí:

- Thử từng chỗ: $924\,000 \times 1017 \approx 9{,}4\times10^8$ phép tính.
- Biến đổi Fourier nhanh: $\approx 3N\log_2 N = 3 \times 1\,048\,576 \times 20 \approx 6{,}3\times10^7$.

Ít hơn khoảng 15 lần cho mỗi góc.

## A4. Cập nhật tăng dần (công thức 4)

Phép đếm có tính cộng. Gọi $\Delta O$ là các ô mới bị chiếm:

$$C_\theta^{mới}=C_\theta^{cũ}+\mathcal F^{-1}\Big[\mathcal F[\Delta O]\cdot\overline{\mathcal F[M_\theta]}\Big]$$

**Ví dụ thật:** đã đặt piece12, sau đó đặt thêm một piece13. $\Delta O = 1092$ ô. Bản đồ cập nhật so với bản đồ tính lại từ đầu lệch đúng **0**. Vị trí vừa chọn đổi từ $C=0$ thành $C=984$.

## A5. Chấm điểm vị trí (công thức 5)

$$S_\theta(x,y)=h\,(x+\alpha w_\theta)+\beta h y-\lambda h K_\theta(x,y),\qquad(\theta^*,x^*,y^*)=\arg\min S_\theta$$

- $x, y$: chỉ số ô. $w_\theta$: bề rộng mặt nạ (ô).
- $K_\theta$: mức tiếp xúc, là tương quan của mặt nạ với dải bao quanh mảnh đã đặt và mép vải (rộng 8 ô = 24 mm), cũng tính bằng biến đổi Fourier nhanh.
- $h=3$, $\alpha=1$, $\beta=0{,}05$, $\lambda=0{,}05$.

### Ví dụ thật: đặt piece13 khi trên vải đã có piece12 ở góc (0, 0)

- Mặt nạ piece13: 58 × 23 ô, 1017 ô có vải.
- Tại ô (0, 0): $C = 831$, bị đè, loại.
- Vị trí tốt nhất: ô $(0, 61)$, tức $(0 \text{ mm}, 183 \text{ mm})$, nằm trên piece12. Tại đó $C=0$, $K=517$.

$$S = 3\times(0+58) + 0{,}05\times3\times61 - 0{,}05\times3\times517 = 174 + 9{,}15 - 77{,}55 = 105{,}6$$

## A6. Kiểm tra bằng hình thật (công thức 6)

$$\mathrm{valid}(P)\iff P\subset[0,L]\times[0,W]\ \wedge\ \forall j:\ \mathrm{dist}(P,Q_j)\ge g+\varepsilon,\qquad g+\varepsilon=1{,}002$$

**Ví dụ:** piece13 ở $y=183$ mm cách piece12 là 3,54 mm ≥ 1,002: hợp lệ.

## A7. Đẩy sát (công thức 7)

$$s^*=\max\{s\in[0,s_{max}]:\ \mathrm{valid}(P+s\mathbf d)\},\qquad P\leftarrow P+s^*\mathbf d$$

Tìm $s^*$ bằng chia đôi khoảng.

**Ví dụ:**

- Đẩy trái: $s^* = 0$ (đã sát mép).
- Đẩy xuống: $s^* = 2{,}536$ mm.
- Sau khi đẩy, cách piece12 đúng **1,002 mm**; đáy mảnh ở $y = 183 - 2{,}536 = 180{,}46$ mm.

---

# Phần B. Đa giác cấm đặt (NFP)

## B1. Đa giác ngoại tiếp hình tròn

$$R=\frac{r}{\cos(\pi/N)}$$

Phương pháp A dùng $N=64$, phương pháp B dùng $N=48$. Ví dụ $r=50$, $N=64$: $R = 50/\cos(2{,}8125°) = 50{,}060$ mm.

## B2. Nở viền (công thức 8)

$$\delta=\tfrac12 g+t+0{,}005 = 0{,}5+0{,}1+0{,}005=0{,}605 \text{ mm}$$

Hai mảnh đã nở không giao nhau thì hai mảnh gốc cách nhau hơn $2(\delta-t)=1{,}01$ mm.

**Ví dụ piece2** (hình thoi, nửa đường chéo $a=9{,}065$, $b=9{,}412$):

- Bán kính nội tiếp: $r_{in} = 1/\sqrt{1/a^2+1/b^2} = 6{,}530$ mm.
- Hệ số phóng: $1+\delta/r_{in} = 1{,}0927$.
- Hình nở: $a'=9{,}905$, $b'=10{,}284$, diện tích $2a'b' = 203{,}7$ mm² (gốc 170,6).

## B3. Dựng NFP (công thức 9)

$$\mathrm{NFP}(A,B)=A\oplus(-B)=\{a-b:\ a\in A,\ b\in B\}$$

Đặt $B$ dời một đoạn $T$:

- $T$ nằm trong NFP: hai mảnh đè nhau.
- $T$ nằm trên viền: chạm nhau.
- $T$ nằm ngoài: tách nhau.

### Ví dụ tính tay: hai mảnh piece2 cùng góc

Đỉnh so với tâm: $(0,-9{,}41),\ (9{,}06,0),\ (0,9{,}41),\ (-9{,}06,0)$.

Hình thoi đối xứng nên $-B = B$, do đó $A\oplus(-B)$ là hình thoi to gấp đôi:

$$\mathrm{NFP}:\quad \frac{|T_x|}{18{,}129}+\frac{|T_y|}{18{,}824}\le 1$$

| $T$ (mm) | Giá trị vế trái | Kết luận (hình gốc) |
|---|---|---|
| (10, 8) | 0,552 + 0,425 = 0,977 | < 1: đè nhau |
| (18,129, 0) | 1,000 | chạm nhau |
| (10, 10) | 0,552 + 0,531 = 1,083 | > 1: tách nhau (khe 1,08 mm) |

Sau khi nở viền, NFP có nửa đường chéo 19,81 và 20,57. Với $T=(10,10)$: $0{,}505+0{,}486=0{,}991<1$, nên **bị loại**. Phép nở viền chặt hơn yêu cầu 1 mm: ở hình này khe tối thiểu là $2\delta = 1{,}21$ mm vì mảnh 4 đỉnh không bị đơn giản hóa.

## B4. Xoay 90° và đối xứng (công thức 10)

$$\mathrm{NFP}(B,A)=-\mathrm{NFP}(A,B)$$

$$\mathrm{NFP}(A_{q_a},B_{q_b})=R_{90q_a}\,\mathrm{NFP}\big(A_0,\ B_{(q_b-q_a)\bmod 4}\big),\qquad R_{90}(x,y)=(-y,x)$$

**Ví dụ:** $A$ xoay 90°, $B$ xoay 270° ($q_a=1$, $q_b=3$). Dùng lại $\mathrm{NFP}(A_0,B_2)$ rồi xoay 90°: đỉnh $(30, 5)$ thành $(-5, 30)$. Số lần dựng giảm khoảng 4 lần.

## B5. Quét cột

Trên mỗi đường $x=x_k$ (cách nhau 3 mm):

$$Y_{đặt\ được}(x_k)=Y_{vùng\ đặt}\ \setminus\ \bigcup_j \big(\mathrm{NFP}_j \cap \{x=x_k\}\big)$$

### Ví dụ thật: hai mảnh piece6 cùng góc, nở viền 0,605 mm

NFP rộng $x, y$ trong khoảng $\pm31{,}70 \times \pm33{,}49$ mm, diện tích 4037,5 mm².

| Cột $T_x$ | Đoạn $T_y$ bị cấm |
|---|---|
| 20 | (−32,83; 32,83) |
| 30 | (−22,67; 22,67) |
| 31 | (−19,18; 19,18) |
| ≥ 31,70 | không cấm |

Giả sử $A$ có điểm mốc ở $(500, 700)$. Mảnh $B$ cao 32,24 mm nên điểm mốc của $B$ được phép $y\in[0;\ 1467{,}76]$. Tại cột $x=520$ ($T_x=20$):

$$Y_{đặt\ được}=[0;\ 667{,}17]\cup[732{,}83;\ 1467{,}76]$$

## B6. Chấm điểm (công thức 11)

$$S=x_{mm}+\beta\,y_{mm}-\lambda K_{mm},\qquad K_{mm}\le 0{,}72\times\text{chu vi mảnh}$$

$K_{mm}$ là chu vi tiếp xúc trong dải 6 mm. Trong mã, $x_{mm}$ tính theo mép phải khi $\alpha=1$; mặc định $\beta=0{,}02$, $\lambda=0{,}05$.

**Ví dụ (số giả định để minh họa):**

| Vị trí | $x$ | $y$ | $K$ | $S$ |
|---|---|---|---|---|
| P1 | 100 | 0 | 40 | 100 + 0 − 2 = 98 |
| P2 | 99 | 200 | 10 | 99 + 4 − 0,5 = 102,5 |

Chọn P1.

## B7. Trượt giảm chồng lấn (công thức 12)

$$E=\sum_{i<j} w_{ij}\,d_{ij}^2,\qquad w_{ij}=1+\lambda_g\,p_{ij}$$

$d_{ij}$ là độ sâu đè, $p_{ij}$ là mức phạt tích lũy. $E=0$ là hết chồng lấn.

**Ví dụ (giả định $\lambda_g=0{,}1$):** cặp 1 đè 2 mm, $p=0$; cặp 2 đè 1 mm, $p=3$.

$$E = 1\times 2^2 + 1{,}3\times 1^2 = 5{,}3$$

---

# Phần C. Học máy chọn số bộ n

## C1. Hồi quy Ridge đoán số bộ

$$z_j=\frac{x_j-\mu_j}{\sigma_j},\qquad \hat r=w^\top z+b,\qquad \hat n=\mathrm{round}(\hat r\, n_{max})$$

**Ví dụ `set_000036`, mô hình A** ($b = 0{,}8153$):

| Đặc trưng | Giá trị $x$ | $z$ | $w$ | $zw$ |
|---|---|---|---|---|
| n_max | 28 | 0,480 | −0,00467 | −0,0022 |
| frac_rem | 0,895 | 1,452 | 0,01159 | 0,0168 |
| pieces | 37 | 1,666 | −0,00581 | −0,0097 |
| long_max_W | 0,256 | −1,181 | 0,0154 | −0,0182 |
| mean_area_frac | 0,00094 | −1,401 | −0,01195 | 0,0167 |
| (các đặc trưng khác) | | | | cộng thêm phần còn lại |

- $\hat r = 0{,}8232$, $\hat n = \mathrm{round}(23{,}05) = 23$ bộ.
- Mô hình B: $\hat r = 0{,}784$, $\hat n = 22$ bộ.

## C2. Hồi quy logistic đoán khả năng xếp được

$$p(n)=\frac{1}{1+e^{-(w^\top z+b)}},\qquad z \text{ gồm đặc trưng đề, } r=n/n_{max} \text{ và } r^2$$

| $n$ | 22 | 23 | 24 | 25 | 26 |
|---|---|---|---|---|---|
| $p_A(n)$ | 0,997 | 0,969 | 0,737 | 0,188 | 0,018 |
| $p_B(n)$ | 0,735 | 0,473 | 0,219 | 0,077 | 0,023 |

**Ví dụ tại $n=24$, mô hình A:** tổng $w^\top z+b = 1{,}032$, nên $p=1/(1+e^{-1{,}032}) = 0{,}737$.

## C3. Cập nhật theo kết quả đã thử

$$p(n\mid lo,hi)=\frac{p(n)-p(hi)}{p(lo)-p(hi)}$$

Chọn $n$ lớn nhất còn $p\ge 0{,}5$.

**Ví dụ:** đã xếp được $lo=23$, đã hỏng $hi=26$.

- $p(24\mid 23,26) = (0{,}737-0{,}018)/(0{,}969-0{,}018) = 0{,}756$
- $p(25\mid 23,26) = (0{,}188-0{,}018)/0{,}951 = 0{,}179$

Thử tiếp **24 bộ**, đúng bằng số bộ lời giải đạt được.

## C4. Ngưỡng bỏ dự đoán (phương pháp B)

Bỏ $\hat n$ nếu $|\hat n-n_{emp}|>\max(2,\ \mathrm{round}(0{,}12\,n_{max}))$. Với $n_{max}=28$, ngưỡng là $\max(2,3)=3$ bộ.

---

# Phần D. Luật dừng và chọn lời giải

- Hạn cứng: $H=T-4=116$ giây.
- Phương pháp B dừng khi đã thử ít nhất 3 đợt không thêm bộ và $t-t^*\ge\max(0{,}25\,T_B,\ t^*)$, với $T_B=114$ giây.
  - Ví dụ $t^*=6{,}8$ giây: $\max(28{,}5;\ 6{,}8)=28{,}5$, dừng sớm nhất ở giây 35,3.
- Khi A đã xong: dừng B nếu $t-t_2\ge\max(0{,}1\,T,\ t_2)$.
  - Ví dụ $t_2=20$: $\max(12, 20)=20$, dừng ở giây 40 nếu B không cải thiện.
- Chọn lời giải: nhiều bộ hơn; nếu bằng thì tìm ra sớm hơn; nếu vẫn bằng thì lấy B.
- Kết quả trên 100 đề: 1803 / 2166 = **0,832** so với $n_{max}$ (chỉ B: 1790; chỉ A: 1671, trong đó A bỏ qua các mốc B đã đạt).

---

# Phụ lục: so sánh nhanh

| | Biến đổi Fourier nhanh (A) | NFP (B) |
|---|---|---|
| Biểu diễn | lưới ô 3 mm | đa giác tọa độ nguyên 0,001 mm |
| Kiểm tra va chạm | $C=\mathcal F^{-1}[\mathcal F O\cdot\overline{\mathcal F M}] = 0$ | điểm nằm ngoài $A\oplus(-B)$ |
| Khe cắt | nới 1,002 mm, kiểm tra lại bằng khoảng cách | nở mỗi mảnh 0,605 mm |
| Góc xoay | 24 đến 48 | 4, 8, 16 hoặc 20 |
| Phần cứng | card đồ họa | bộ xử lý trung tâm, 4 luồng |
