# ose-lab

Mô phỏng chính xác quy mô nhỏ cơ chế **Order-Space Exploration (OSE)**
của Hashemzadeh, Huang, Chandar & Côté, *Sample the Order, Not the
Token: Test-Time Scaling for Masked Diffusion Language Models*
([arXiv:2612.30508v1](https://arxiv.org/abs/2612.30508v1), nộp
18/12/2026). Đã đọc abstract + toàn văn HTML Mục 1–4 và đầu Mục 5:
sampler mặc định của Dream gần như xác định và trái-sang-phải (98,1%
commit tại vị trí masked trái nhất trên GSM8K), tăng nhiệt độ làm sụp
độ dài/độ chính xác, OSE nhiễu thứ tự unmask bằng Plackett–Luce một
tham số λ (phương trình 1) rồi majority vote, lập luận bất biến thứ tự
của mô hình hoàn hảo (Mệnh đề 4.3), bất nhất quán phân tích ι = I(thứ
tự; đầu ra) chặn chi phí đa dạng (Mệnh đề 4.4), điều kiện vote qua biên
p*−w (Mệnh đề 4.5) và rollout GRPO không cần trọng số importance (Mệnh
đề 4.6). Số liệu mô hình thật (đa dạng tăng 2–5×, thắng self-consistency
tới 45,5 điểm trên Dream, MATH500 35%→6% khi tăng nhiệt độ) là số tác
giả công bố, **chưa tự tái lập** ở đây — lab kiểm chứng cơ chế bằng số
học hữu tỉ chính xác trên canvas đồ chơi (thư viện chuẩn thuần, mọi
phân phối liệt kê trọn vẹn bằng `Fraction`, không lấy mẫu).

Analogue khai báo rõ: canvas 4 vị trí nhị phân, phân phối chung P từ
trọng số đồng thuận kề + bias từng vị trí; conditional của mô hình là
conditional thật của P **làm sắc** bởi số mũ nguyên e ≥ 1 (analogue hữu
tỉ của nhiệt độ T = 1/e; cài đặt công bố T = 0,1 làm sắc, và chính điều
đó khiến conditional đã temper không còn là conditional của một phân
phối chung nào — Ví dụ C.4 của bài báo). Nhiễu Plackett–Luce
exp(−rank/λ) được tham số hoá bằng tỉ số hữu tỉ r = exp(−1/λ) nên trọng
số là r^(rank−1) chính xác; r = 1/3 ứng với λ = 1/ln 3 ≈ 0,91, gần λ = 1
cố định của bài báo; r = 0 là sampler mặc định, r = 1 là thứ tự ngẫu
nhiên đều. Xếp hạng vị trí theo xác suất token khả thi nhất, hòa thì
trái nhất. Đáp án = tổng dãy, đáp án đúng 3.

## Phát hiện chính

- **Bất biến thứ tự là đẳng thức tuyệt đối, và nó gãy ngay khi làm
  sắc**: mô hình hoàn hảo (e = 1) cho phân phối đầu ra **bằng đúng P ở
  cả 24 thứ tự** và mọi hỗn hợp r (TV = 0 tuyệt đối, kể cả canvas 5 vị
  trí khác). Chỉ cần e = 2, TV từng thành viên so với P đã 0,212–0,276
  và độ chính xác từng thứ tự trải 0,266–0,354; e = 6 trải 0,102–0,485.
  Nhiệt độ phá mô hình hoàn hảo cả hai phía: làm phẳng a = 1/2 đưa TV
  tới 0,249 và độ chính xác 0,302→0,278 — trục thứ tự bảo toàn phân
  phối ở mọi λ, trục nhiệt độ chỉ ở T = 1 (Mệnh đề 4.3).
- **Sampler mặc định gần như trái-sang-phải và xác định**: thứ tự thực
  hiện trái-sang-phải với xác suất 0,992 (bài báo: 98,1% commit trái
  nhất). Với token greedy, mặc định cho **một đáp án duy nhất** (đa
  dạng 0, vote phẳng tuyệt đối theo N); OSE r = 1/3 tách thành
  {đúng 0,596, sai 0,404}, đa dạng 0,482; thứ tự đều cho đúng 0,500/0,500
  — vote khi đó thua cả mặc định.
- **Biên vote mở ra bằng cách trải khối sai, không phải nâng p\***:
  mặc định p* = 0,395, w = 0,391, biên 0,004 (vote@16 chỉ 0,430, tệ hơn
  một lần rút vì hòa tính là sai). r = 1/3: p* giảm nhẹ 0,381 (−0,014)
  nhưng w sụp 0,391→0,292 (−0,099, gấp 7 lần), biên 0,089 — đúng cơ chế
  Mục 4.3 của bài báo. Nhưng **tối ưu vote ở N hữu hạn nằm ở r nhỏ hơn
  tối ưu biên**: vote@16 đạt đỉnh tại r = 1/5 (0,480) chứ không phải
  r = 1/3 (0,465) vì p* thấp hơn phải trả giá khi N chưa lớn; thứ tự đều
  (r = 1) biên âm −0,024, vote@16 0,331 — nhiễu quá tay tự giết mình.
- **ι đo đúng chi phí, cận thì lỏng**: ι = 0 tuyệt đối khi e = 1, tăng
  đơn điệu theo e (0,011/0,049/0,104 nat tại e = 2/3/4, r = 1/3). Cận
  √(2ι) = 0,314 trong khi độ lệch độ chính xác thực tế trung bình theo
  thứ tự chỉ 0,026 — lỏng ~12×, đúng cảnh báo "định tính, không chặt"
  của bài báo. Cận Hoeffding của Mệnh đề 4.5 còn vô dụng hơn ở quy mô
  này: K·exp(−Nm²/2) = 4,69 tại N = 16 (xác suất vote sai thật 0,535).
- **Luật hạng Plackett–Luce khớp công thức**: m = 8, r = 1/3 giữ lựa
  chọn mặc định với xác suất 0,667 = 1−e^(−1/λ), hạng trung bình 1,50,
  P(hạng > 4) = 0,012 — nhiễu rất cục bộ như Phụ lục C.2 khẳng định.
- **Đuôi padding và vách nucleus**: canvas 3 vị trí suy luận + 2 padding
  (max-prob 3/5 so 99/100, nucleus top-p 0,9): dưới vách làm sắc e ≤ 5,
  padding là vị trí tự tin nhất và bị commit trước suy luận với xác
  suất **1,000** (cắt ngắn đáp án — cơ chế sụp độ dài của bài báo); từ
  e = 6 mọi điểm số hòa đúng 0, tie-break trái nhất cứu mặc định
  (0,000). Nhiễu **điểm số** thay vì hạng tại điểm hòa cho thứ tự đều,
  cắt ngắn 0,900 — đúng cảnh báo Phụ lục C.3. Nhưng nhiễu hạng cũng
  không miễn phí ở canvas ngắn: OSE r = 1/3 cắt ngắn 0,398 vì khoảng
  cách hạng tới đuôi padding chỉ vài bậc (trên canvas 256 của bài báo
  tính cục bộ bảo vệ tốt hơn nhiều).
- **Commit song song là lỗi thật, và có thể "may mắn"**: gộp block
  (0,1)(2,3) vẽ token độc lập cho TV 0,285 so với tuần tự — nhưng độ
  chính xác lại nhảy 0,396→0,650 trong đồ chơi này, trong khi block
  (0,3)(1,2) sụp còn 0,250 (TV 0,400). Lỗi song song không có dấu cố
  định; nó là một phân phối khác hẳn, tốt hay xấu tùy hình học.
- **Block decoder giới hạn lợi ích**: nhiễu chỉ trong block (0,1)(2,3)
  cho biên 0,055 so với 0,089 toàn cục, nhưng vote@16 lại cao hơn
  (0,480 so 0,465) vì p* giữ được 0,394 — cùng đánh đổi p*/biên như
  trên. Block hẹp (0,)(1,2)(3,) gần như không mở được biên (0,005).
- **GRPO: OSE chỉ cứu khi sampler gần xác định**: với token lấy mẫu,
  P(nhóm zero-gradient) tại G = 8 đã thấp sẵn (0,019 mặc định) và OSE
  không cải thiện (0,022 — p* thấp hơn còn hại nhẹ). Với token greedy,
  mặc định zero-gradient **1,000** mọi G, OSE r = 1/3 đưa xuống 0,017 —
  đúng chế độ bài báo vận hành (Dream gần xác định).
- **Hiệu quả khám phá η sụp theo r**: bước đầu tiên khỏi mặc định
  η = dD/dA ≈ 24 (đa dạng gần như miễn phí), r = 1/5 còn 0,96, r = 1/3
  còn 0,35, thứ tự đều 0,10. Trục nhiệt độ từ cùng điểm: η ≈ 0,52–0,56,
  làm phẳng η âm (đa dạng giảm mà lỗi tăng). Thứ tự thắng nhiệt độ ở
  bước nhỏ, thua ở bước lớn — λ = 1 của bài báo nằm đúng vùng η ~ 1.
- **Vote có trọng số thắng chủ yếu nhờ phá hòa**: tại N = 2, plurality
  (hòa tính sai) chỉ 0,145, vote trọng số analogue eq. 17 đạt 0,393;
  N = 5: 0,312 so 0,473. Chuẩn hoá đáp án (gộp hai dạng bề mặt của đáp
  án 2) gần như không đổi vote@8 ở đây (0,371 so 0,372) vì dạng phụ chỉ
  chiếm 0,001 khối lượng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test, ~1,5 giây
python3 benchmarks/bench_ose.py         # 15 bảng, ~17 giây
```

## English summary

Exact rational laboratory for Order-Space Exploration (arXiv:2612.30508)
on a 4-position binary canvas. A perfect model's output distribution is
exactly order-invariant (TV = 0 over all 24 orders, any mixture), while
sharpened conditionals (the rational analogue of the published T = 0.1)
break invariance immediately (member TV 0.21–0.65). The default sampler
realises left-to-right order with probability 0.992 and is fully
deterministic under greedy tokens. Plackett–Luce order perturbation at
r = 1/3 (λ ≈ 0.91) opens the vote margin 0.004 → 0.089 almost entirely
by spreading the wrong mass (w −0.099 vs p* −0.014), but the finite-N
vote optimum sits at smaller r (vote@16 peaks at r = 1/5), and uniform
order makes the margin negative. The inconsistency ι = I(order; output)
is exactly 0 iff consistent and grows with sharpening; the √(2ι) cost
bound is ~12× loose and the Hoeffding vote bound vacuous at this scale.
A padding-tail canvas reproduces the nucleus-tie cliff: truncation
probability 1.000 below the sharpening cliff, 0.000 above it, 0.900
under score perturbation vs 0.398 under rank perturbation. Parallel
block commits move the distribution by TV ≈ 0.3 with no fixed sign.
OSE rescues GRPO zero-gradient groups only in the near-deterministic
regime (1.000 → 0.017 at G = 8 under greedy tokens). Exploration
efficiency η starts at ≈24 for the first order step and falls below the
temperature axis once r ≳ 1/3.
