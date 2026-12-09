# Day 23 · Báo cáo · nhánh AV

- Họ tên: Vũ Văn Trường
- MSSV: 2A202603910
- Nhánh chính: AV (có làm bonus ORU)
- Dùng AI thế nào (nếu có): dùng Claude Code (AI agent) để viết hỗ trợ `solution.py`, chạy các lệnh `run_lab.py` / `verify.py` và soạn nháp báo cáo. Tôi đã đọc lại từng hàm và từng con số. Có một script phân tích phụ `report/individual/tools/analyze.py` (nằm ngoài `src/`, không sửa tệp given; chạy từ `src/av`: `python ../../report/individual/tools/analyze.py`, đầu ra lưu ở `report/individual/tools/analyze_output.txt`): nó gói (wrap) `associate` và `oru_reupdate` để đếm số ứng viên trong gate, số lần greedy ≠ Hungarian, độ dài quãng ORU, và in quỹ đạo của ví dụ đổi ID ở mục 5. Các số đó được ghi rõ là "script phụ" và tái lập được bằng lệnh trên (tracker tất định theo seed).

Ghi chú: nếu không nói gì thêm thì số là trung bình 4 seed, có ghi split (tuning / eval) và mật độ (normal / dense). Số lấy từ `src/av/results.json` và `src/av/results/*.csv`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dòng cuối): `24 passed in 1.36s` (tính cả 2 test bonus ORU).

TODO tôi thấy khó nhất là TODO 4 (`associate`). Ban đầu tôi định chạy Hungarian xong rồi mới lọc các cặp vượt gate, nhưng làm vậy sẽ mất cặp hợp lệ, ví dụ `[[.49, .51], [0, .49]]` với `max_cost = .5`. Cách đúng là đổi các ô vượt gate thành `INF_COST` trước khi giải, giải xong thì bỏ những cặp vẫn vượt gate. Greedy thì sắp xếp các ô theo cost tăng dần, gặp ô vượt `max_cost` là dừng. Ở TODO 2 tôi tính `K = solve(S, H P)ᵀ` thay vì nghịch đảo S, dùng dạng Joseph và đối xứng hoá lại P cho đỡ sai số.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (nguyên văn `predictions.A.text`):

> Tôi đoán HOTA trung bình 4 seed tuning (normal) cao nhất ở σa 2–4 với σR×1–2, không phải mặc định σa 1·σR×1. Cơ chế: nhiễu thật lớn hơn danh định và không Gauss (xe máy lượn, xe phanh/đổi làn), nên với σa 1 bộ lọc tự tin quá mức: NIS_mean mặc định ≫ 2 (overconfident), P quá hẹp khiến gate χ² 9.21 loại nhầm phép đo đúng → mất ID, IDSW tăng. Tăng σa làm P rộng ra, NIS giảm về gần 2. Nhưng σa 8 hoặc σR×3 làm gate quá rộng, dễ ghép nhầm bóng ma/xe bên cạnh, RMSE_pos tăng. Tôi đoán ô NIS gần 2 nhất (σa lớn, σR×3) KHÔNG trùng ô HOTA cao nhất. Hai ô cùng tỉ lệ σa/σR (1·1 và 2·2) cho NIS khác nhau vì NIS phụ thuộc độ lớn tuyệt đối của S chứ không chỉ tỉ lệ; HOTA thay đổi ít hơn vì gain Kalman gần như chỉ phụ thuộc tỉ lệ q/r.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.4484 | 0.4152 | 2.7452 |
| chọn | σa 8 · σR×3 | 0.6473 | 0.6135 | 0.4595 |

- **Q và R chọn thế nào:** runner chạy lưới 4×3, σa ∈ {1, 2, 4, 8} m/s² và σR ∈ {×1, ×2, ×3}, rồi lấy ô có HOTA trung bình 4 seed tuning (normal) cao nhất. Eval chỉ dùng để báo cáo. Ô được chọn là σa 8 · σR×3, nằm ngay góc lưới, và HOTA vẫn còn đang tăng theo cả hai trục, nên có thể điểm tốt nhất còn nằm ngoài lưới. Theo tôi hiểu, σa 8 m/s² không phải là gia tốc thật của xe. Nó đang gánh phần chuyển động mà mô hình CV không mô tả được (xe máy lượn, đổi làn), đồng thời bù cho gate χ² cố định 9.21: P to ra thì gate rộng ra, đỡ bị mất ghép.
- **NIS của cấu hình chọn so với 2:** NIS_mean là 0.479 (tuning, normal) và 0.4595 (eval, normal), thấp hơn 2 khoảng 1.52–1.54. `nis_check` cho ra `underconfident` ở cả 8 seed (ngưỡng 0.8·2 = 1.6). Tức là bộ lọc đang quá thận trọng: S = HPHᵀ + R lớn hơn sai lệch thật khá nhiều. Lý do là σR×3 làm phương sai R tăng 9 lần, trong khi nhiễu LiDAR thật chỉ xấp xỉ mức danh định. NIS_in95 = 0.8772 (tuning), thấp hơn 0.95 vì nhiều mẫu rơi xuống dưới phân vị 2.5 % (0.0506). Cấu hình mặc định thì ngược lại: NIS_mean 2.6803 (tuning) > 1.2·2 = 2.4 nên là `overconfident`, nhưng NIS_in95 = 0.931 lại gần 0.95. Tôi hiểu là phần lớn phần dư vẫn khớp χ²(2), chỉ có một số ít giá trị rất lớn (xe máy lượn, xe vừa ló ra sau vật che) kéo trung bình lên.

  Về gate và việc ghép cặp: NIS chỉ được tính trên những cặp đã qua gate 9.21 và được ghép. Gate cắt bớt đuôi nên NIS bị kéo thấp xuống. Ngược lại, khi gate rộng mà ghép nhầm sang xe bên cạnh thì NIS bị đẩy lên. Ở cấu hình mặc định, những phần dư lớn nhất bị gate loại luôn, nên chúng không xuất hiện trong NIS mà thành "mất ghép": track bị xoá rồi mở lại (n_tracks 48.5 trong khi chỉ có khoảng 14 vật thật, IDSW 59.5, tuning normal).
- **Hai ô cùng tỉ lệ σa / σR:** từ σa 1·σR×1 lên σa 2·σR×2 (Q và R cùng nhân 4), HOTA tuning tăng từ 0.4484 lên 0.5963, NIS_mean giảm từ 2.6803 xuống 1.1345. Tương tự, σa 2·σR×1 → σa 4·σR×2 cho HOTA 0.484 → 0.620 và NIS 2.625 → 0.948. Theo lý thuyết, với Kalman tuyến tính, nếu Q, R và P₀ cùng nhân c thì K và x giữ nguyên, P nhân c, NIS chia c. Phần ước lượng đúng là gần như không đổi: RMSE_pos chỉ từ 0.2445 lên 0.2705. Nhưng HOTA lại đổi nhiều, tôi nghĩ vì ba lý do:
  1. Gate χ² vẫn cố định 9.21 trong khi d² bị chia khoảng c, nên thực chất gate rộng ra 4 lần (tính theo d²). Các phép đo đúng nhưng lệch nhiều không còn bị loại nữa: IDSW 59.5 → 9.5, n_tracks 48.5 → 18.5.
  2. P₀ của vận tốc cố định 10², không nhân theo c.
  3. Tập cặp được ghép cũng thay đổi, nên NIS chỉ giảm 2.36 lần chứ không phải 4 lần (phần đuôi trước đây bị gate loại thì giờ được tính vào).
- **Dự đoán đúng hay sai:** Tôi đoán đúng hướng: mặc định là overconfident, tăng σa/σR thì NIS giảm và HOTA tăng, ô có NIS gần 2 không trùng ô HOTA cao nhất, và cùng q/r thì NIS vẫn khác nhau. Tôi đoán sai chỗ HOTA đạt đỉnh ở σa 2–4·σR×1–2 và gate rộng sẽ gây hại: thực tế HOTA tăng liên tục tới tận góc σa 8·σR×3. Tôi cũng sai khi nói HOTA ít thay đổi giữa hai ô cùng q/r, vì thực tế nó tăng +0.148. Nhìn lại thì trong cảnh này lỗi nặng nhất là mất ghép (track chết, sinh ID mới), không phải ghép nhầm. Các xe cách nhau khá xa so với kích thước gate (luật bám xe không cho hai xe chồng lên nhau), nên mở rộng gate tới σR×3 gần như không bị phạt gì, chỉ có RMSE_pos tăng nhẹ (0.2445 → 0.2933, tuning). HOTA chọn cấu hình tốt cho liên kết, còn NIS đánh giá xem phần dư có đúng phân phối không, và khi nhiễu có đuôi dày thì hai tiêu chí này không chỉ cùng một ô.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (nguyên văn `predictions.B.text`):

> Tôi đoán (HOTA trung bình 4 seed, normal, nền σa 8·σR×3 chọn ở A): cặp chỉ khác một thành phần tăng HOTA nhiều nhất là Euclid 2 m → Mahalanobis (cùng greedy, 1 tầng), vì gate Euclid cố định 2 m quá chặt với xe ở xa (σ tăng theo khoảng cách) và sau quãng predict dài P đã nở nhưng gate Euclid không nở theo → mất ghép, đổi ID. Bậc thứ hai là ByteTrack 2 tầng (+0.01–0.03 HOTA) vì xe sau xe buýt chỉ còn phép đo điểm thấp; tầng hai giữ được track thay vì để nó coast rồi bị xoá. Greedy → Hungarian gần như không đổi (|ΔHOTA| < 0.005) vì xe tuân luật bám xe, ít khi hai track cạnh tranh cùng một phép đo trong gate, nên ma trận cost gần như chéo. Ở dense (16 xe máy) khoảng cách Hungarian−greedy và lợi ích Mahalanobis lớn hơn một chút nhưng thứ tự kết luận không đổi.

| bậc (eval, trung bình 4 seed) | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.5802 | 0.6552 | 5.0 | 0.5076 |
| Mahalanobis · greedy · 1 tầng | 0.5959 | 0.6870 | 5.75 | 0.5034 |
| Mahalanobis · Hungarian · 1 tầng | 0.5960 | 0.6870 | 5.75 | 0.4999 |
| + ByteTrack 2 tầng | 0.6135 | 0.7045 | 5.0 | 0.5692 |
| Euclid 2 m · Hungarian · 2 tầng | 0.5947 | 0.6734 | 4.5 | 0.5452 |

(IDF1 và IDSW là eval normal.)

- **Cặp chỉ khác một thành phần tăng HOTA nhiều nhất.** Trên eval normal tôi so được các cặp sau:
  - Euclid → Mahalanobis (Hungarian, 2 tầng): 0.5947 → 0.6135, +0.0188
  - 1 tầng → ByteTrack 2 tầng (Mahalanobis, Hungarian): 0.5960 → 0.6135, +0.0175
  - Euclid → Mahalanobis (greedy, 1 tầng): +0.0157
  - greedy → Hungarian: +0.0001

  Nhìn trung bình thì hai cặp đầu gần bằng nhau. Nhưng khi xem từng seed trong `results/B.csv` thì khác: mức +0.0188 của Euclid → Mahalanobis (2 tầng) gần như chỉ đến từ seed 859177 (+0.074), ba seed còn lại là +0.0027, −0.0009, −0.0009. ByteTrack thì tăng ở cả 4 seed (+0.024, +0.009, +0.004, +0.033). Vì vậy tôi kết luận ByteTrack 2 tầng là bước cải thiện đáng tin nhất. ByteTrack cũng thắng rõ ở tuning normal (+0.0464 so với +0.0211 của Euclid → Mahalanobis 2 tầng) và eval dense (+0.0693 so với +0.0240).

  Cơ chế của ByteTrack: DetA tăng 0.5616 → 0.5812 và FN giảm 1145 → 1080.75 (eval normal). Xe bị xe buýt hoặc xe tải che một phần chỉ còn vài điểm LiDAR với điểm tin cậy thấp. Tầng hai (gate chặt hơn, 5.99) cho phép dùng các điểm này để giữ track, thay vì để track coast rồi bị xoá. Còn Mahalanobis giúp ở cấu hình 2 tầng vì gate tầng hai của Euclid cố định 0.8·2 = 1.6 m, trong khi gate Mahalanobis 5.99 nở theo P sau vài bước coast. Nhờ vậy track bị che vẫn bắt lại được phép đo điểm thấp: AssA 0.6143 → 0.6507.
- **Hungarian so với greedy:** chênh +0.0001 HOTA ở eval normal (IDF1 và IDSW giống hệt), −0.0035 ở eval dense, +0.0096 ở tuning normal. Để hiểu vì sao ít như vậy, tôi đếm bằng script phụ (4 seed tuning, Mahalanobis 1 tầng, σa 8·σR×3): mỗi track có trung bình 1.19 ứng viên trong gate (dense: 1.16), chỉ 18 % track (dense: 15 %) có nhiều hơn một ứng viên. Greedy và Hungarian ra kết quả khác nhau ở 7/1703 ma trận cost (normal) và 12/1726 (dense). Ma trận sau gate gần như chéo nên hai cách gán gần như luôn giống nhau, chỉ khác ở vài khung có hai xe máy đi sát nhau.
- **`dense` có đổi kết luận không:** Có, một phần. Ở dense, ByteTrack còn quan trọng hơn (+0.0693 HOTA eval dense, so với +0.0175 ở normal). Nhưng với 1 tầng, Mahalanobis không còn hơn Euclid nữa: 0.5076 → 0.5034 (greedy), IDSW 10.75 → 16.5. Tôi nghĩ là do σR×3 làm gate Mahalanobis rộng hơn 2 m ở tầm xa, mà dense có tới 16 xe máy nên gate gom thêm ứng viên cạnh tranh và gây đổi ID. Hungarian vẫn không khác greedy bao nhiêu. So với dự đoán: tôi đúng ở chỗ Hungarian ≈ greedy (|Δ| < 0.005 trên eval ở cả hai mật độ, dù tuning normal là 0.0096) và Mahalanobis có lợi ở normal. Tôi sai ở chỗ coi Euclid → Mahalanobis (greedy, 1 tầng) là bước lớn nhất, vì nó nhỏ hơn ByteTrack và ở dense còn bị âm. Tôi cũng sai khi đoán dense không đổi thứ tự.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (nguyên văn `predictions.C.text`):

> Tôi đoán (HOTA trung bình 4 seed tuning, normal, nền chọn ở B): max_age là núm quan trọng hơn n_init. max_age 3 (0.3 s) tệ nhất: mọi lần che ngắn (xe máy sau ô tô, xe sau xe buýt) đều làm track bị xoá rồi mở lại ID mới → IDSW và AssA xấu. max_age 40 (4 s) cho HOTA cao nhất vì giữ được track qua phần lớn quãng bị che; xe buýt dừng 7 s dài hơn 4 s nên vẫn có vài lần đổi ID, nhưng 40 bước với σa 8 làm P nở rất rộng nên có nguy cơ ghép nhầm, lợi ích sẽ nhỏ dần chứ không tăng mãi. n_init 1 làm FP tăng rõ (bóng ma do mưa, biển báo được xuất ngay) và MOTA giảm; n_init 5 giảm FP nhưng mất vài khung đầu mỗi track nên DetA/HOTA giảm nhẹ. Dự đoán chọn: n_init 3 · max_age 40.

- **Cấu hình chọn:** `n_init 1 · max_age 10` (HOTA tuning normal 0.6653). So với mặc định `n_init 3 · max_age 10` trên eval normal: HOTA 0.6135 → 0.6381, FP 6.0 → 18.0, IDSW 5.0 → 6.25, FN 1080.75 → 983.5, DetA 0.5812 → 0.6157.
- **Đánh đổi:** `n_init` nhỏ thì track được xuất ngay từ khung đầu tiên. Recall tăng (FN giảm khoảng 97) nhưng FP tăng gấp 3 (bóng ma, biển báo, và track trùng sinh ra khi một xe vừa bị mất ghép). Với HOTA thì phần recall có lợi hơn. `max_age` dài thì giữ được track qua quãng bị che lâu hơn, nhưng với σa 8, sau 40 bước P nở tới cỡ hàng chục mét. Lúc đó track "ma" dễ nuốt nhầm detection của xe khác hoặc bóng ma: `n_init 3 · max_age 40` có IDSW 16.0 và FP 35.75, so với 5.0 và 5.5 khi `max_age 10` (tuning normal). Còn `max_age 3` thì track bị vỡ vụn: `n_init 3 · max_age 3` có n_tracks 20.0, so với 13.5.
- **So với dự đoán:** tôi đúng ở chỗ max_age 3 tệ (HOTA 0.5773 với n_init 3) và max_age là núm có ảnh hưởng mạnh. Tôi sai khi chọn max_age 40: ngay cả với n_init 3 nó vẫn kém max_age 10 (0.6220 so với 0.6473), tức cái giá của việc P nở rộng lớn hơn tôi nghĩ. Hơn nữa xe buýt dừng 7 s (70 bước), còn dài hơn 40 bước, nên max_age 40 không cứu được trường hợp đó mà chỉ làm tăng ghép nhầm. Tôi cũng sai về n_init 1: FP có tăng như tôi đoán, nhưng HOTA và cả MOTA đều tăng (MOTA eval 0.6101 → 0.6397), vì FN giảm nhiều hơn FP tăng.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (cấu hình C, tuning, normal; cộng 4 seed từ `results/diagnose_tuning.csv`):

| id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 28 | 12 | 10 | 42 | 8 | 12 | 7 |

(Theo seed: 432060 có 14, 76062 có 10, 950192 có 13, 822291 có 13.)

- **Loại đổi ID nhiều nhất:** `swap_0gap` (28/50), và gần như toàn bộ là xe máy (42/50). Tôi để ý nhiều sự kiện đi theo cặp "A → B rồi B → A" ở ngay bước sau. Ví dụ seed 950192: actor 16 đổi 16 → 1 lúc 14.8 s rồi 1 → 16 lúc 14.9 s; actor 11 đổi 9 → 16 lúc 16.7 s rồi 16 → 9 lúc 16.8 s. Đây là hai track nằm sát nhau giành nhau một xe máy trong một khung. Gate rộng (σR×3) chứa được cả hai xe, còn n_init 1 làm track trùng vừa sinh ra được xuất ngay. Cờ đi kèm nhiều nhất là `pair_bikes` (12/50, chủ yếu ở seed 432060 và 822291), sau đó là `after_occlusion` (7/50, chủ yếu ở seed 432060).
- **Ví dụ cụ thể:** seed 432060 (tuning index 0), t = 2.3 s, actor 17 (xe máy) đổi ID 6 → 7, đồng thời actor 18 đổi ID 7 → 6 (`pair_bike = True`). Tôi mở bằng trình xem: `python run_lab.py view --mssv 2A202603910 --index 0` → `results/view_tuning0_normal.html` (không commit theo `.gitignore`), chọn chế độ Top rồi tua qua 2.0 → 2.3 → 2.5 s. Xe tự hành chạy ở làn giữa, cặp xe máy ở làn phải, cách phía trước khoảng 20 m.

  | 2.0 s: chỉ có track #6 trên cặp xe máy | 2.5 s: #7 ở xe trên (xe 17), #6 ở xe dưới (xe 18) |
  |---|---|
  | ![t=2.0 s](img/swap_t2.0.png) | ![t=2.5 s](img/swap_t2.5.png) |

  ![Toàn cảnh t=2.3 s, seed 432060](img/swap_t2.3_full.jpg)

  Quỹ đạo bên dưới in từ script phụ (vị trí world, m), khớp với những gì thấy trên trình xem:

  | t (s) | xe 17 (thật) | xe 18 (thật) | track 6 | track 7 |
  |---|---|---|---|---|
  | 1.9 | (31.8, −1.6) | (31.5, −2.7) | (31.8, −1.4) | – |
  | 2.1 | (33.4, −1.6) | (33.1, −2.7) | (33.3, −1.8) | (33.3, −1.9) |
  | 2.3 | (35.0, −1.6) | (34.7, −2.7) | (34.8, −2.5) | (35.1, −1.4) |
  | 2.5 | (36.6, −1.6) | (36.3, −2.7) | (36.3, −2.8) | (36.6, −1.6) |

  Hai xe máy chạy song song, lệch ngang nhau 1.1 m, ở tầm khoảng 33 m. Track 6 bám xe 17 tới 2.0 s, sau đó trượt ngang sang xe 18 trong khoảng 0.3 s, còn track 7 xuất hiện trên xe 17. Một chi tiết: trong `diagnose_tuning_events.csv`, actor 18 có `old_id` 7 với `gap_steps = 2` (nhóm gap_2_10). Nghĩa là ở khung 2.1 s metric đã gán track 7 cho xe 18, lúc cả track 6 và 7 đều nằm sát nhau ở y ≈ −1.8 m, giữa hai xe (xem bảng). Sau đó hai ID chia lại xe: actor 17 đổi 6 → 7 (gap 1), actor 18 đổi 7 → 6 (gap 2).

  Tôi tính thử: ở tầm 33 m, σR = 3·(0.10 + 0.004·33) ≈ 0.70 m. Vì S ⪰ R nên d² từ track tới xe bên cạnh nhiều nhất là (1.1/0.70)² ≈ 2.5 < 9.21. Tức là cả hai xe đều nằm trong gate của mỗi track. Cost Mahalanobis chỉ dựa vào vị trí, σa 8 lại cho phép gia tốc ngang lớn, nên tracker không có căn cứ gì để phân biệt hai xe.
- **Tracker cần thêm thông tin gì:** cần một đặc trưng để nhận dạng ngoài vị trí tâm, ví dụ kích thước hoặc hình dạng cụm điểm LiDAR, cường độ phản xạ, hoặc embedding ngoại hình. Ngoài ra có thể dùng mô hình chuyển động có ràng buộc làn, với nhiễu quá trình khác nhau theo hai hướng (σa ngang nhỏ hơn σa dọc), để track không "nhảy" ngang 1 m trong 0.3 s. Một cách khác là hoãn quyết định qua vài khung (MHT / JPDA) khi có hai ứng viên cùng nằm trong gate. Còn nhóm `gap_11plus` (10/50, ví dụ seed 432060 lúc 8.3 s, ID 8 → 12, gap 67 bước, sau khi bị che) thì cần trí nhớ dài hạn để nhận lại xe sau khi track đã bị xoá (max_age 10 < 67 bước).

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (nguyên văn `predictions.D.text`):

  > Giả thuyết: bật ORU (oru=true, một thay đổi chính, mọi khóa khác giữ cấu hình chọn ở C: σa 8·σR×3, ByteTrack, n_init 1, max_age 10) chỉ thay đổi HOTA rất ít, |ΔHOTA| < 0.01 trên trung bình 4 seed ở cả normal và dense. Cơ chế: ORU chỉ chạy khi track quay lại sau ít nhất 1 bước thiếu phép đo và trước khi bị xoá (gap 2..11 bước vì max_age 10). Theo diagnose, phần lớn lần đổi ID là swap_0gap (28/50, gap 1, ORU không kích hoạt) hoặc gap_11plus (10/50, track đã bị xoá, ORU không cứu được); chỉ nhóm gap_2_10 (12/50) có thể được lợi. Thêm nữa σa 8 làm P nở nhanh nên sau quãng ngắn update thường đã kéo vận tốc về đúng, ORU khó làm khác biệt. Có thể RMSE_pos giảm nhẹ ngay sau khi xe máy ló ra sau ô tô, IDSW giảm 0–2.

- **Các lần thử trên tuning:** tôi chỉ thử một nhãn là `oru` (`configs/D-oru.json`): HOTA tuning normal 0.6493 (C-chosen là 0.6653), dense 0.6039 (C-chosen là 0.6043). Tôi vẫn chốt nhãn này bằng `--final` dù tuning không tốt hơn, vì mục tiêu của D lần này là đo xem ORU có tác dụng gì không (bonus nhánh AV yêu cầu bật `oru` trong D và đo cả tuning lẫn eval), chứ không phải tìm cấu hình tốt nhất. Tôi quyết định chốt trước khi chạy eval, và eval chỉ chạy một lần.
- **Thay đổi** (`configs/D-oru.json`): một khóa chính, không có khóa phụ.

  ```json
  {
    "oru": true
  }
  ```

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.6653 | 0.6043 | 0.6381 | 0.5860 | 6.25 |
| oru (nhãn đã `--final`) | 0.6493 | 0.6039 | 0.6297 | 0.5867 | 6.5 |

- **Kết luận và cơ chế:** ORU không giúp được trong kịch bản này. HOTA eval normal giảm 0.0084, eval dense tăng 0.0007, tuning normal giảm 0.016. Giả thuyết |ΔHOTA| < 0.01 đúng ở dense và eval normal, sai ở tuning normal. Hướng thì tôi đoán sai: tôi nghĩ ORU trung tính hoặc giúp một chút, thực tế nó làm kết quả hơi xấu đi. Những gì tôi tìm được:
  1. **Quãng mất dấu thực tế rất ngắn.** Theo script phụ, ORU chạy 1907 lần trên 4 seed tuning normal. Trong đó gap = 2 bước (tức chỉ thiếu 1 scan) chiếm 1407 lần (74 %), gap 3 có 332 lần, gap ≤ 4 chiếm 96 %, lớn nhất là 11. Những quãng che dài như lúc xe buýt dừng (khoảng 70 bước) thì vượt `max_age 10`, track đã bị xoá trước khi ORU kịp chạy.
  2. **Với gap 2, ORU thêm một phép đo ảo** ở giữa đoạn, với độ tin cậy bằng R. Bộ lọc được update hai lần thay vì một, nên P co lại nhiều hơn mức thông tin thật. Điều này thể hiện ở NIS_mean tăng 0.4633 → 0.4862 (eval normal) và 0.5057 → 0.528 (eval dense). Vận tốc sau ORU bằng (z_new − z_last)/(2·dt). Nếu z_new thực ra là của xe máy bên cạnh (đúng kiểu lỗi `pair_bikes` ở mục 5), ORU sẽ viết lại cả đoạn vừa qua cho khớp với xe sai và "khoá" track vào xe đó. Vì vậy IDSW không tăng nhưng ID sai được giữ lâu hơn: ở tuning normal IDSW 8.5 → 7.5, nhưng IDF1 0.7773 → 0.7472 và AssA 0.6878 → 0.6661.
  3. **Theo từng seed** (`results/D_tuning.csv`, `results/D.csv`): trên tuning normal, ORU làm HOTA giảm ở cả 4 seed (432060 −0.0005, 76062 −0.0109, 950192 −0.0319, 822291 −0.0207), nên tác động xấu là nhất quán chứ không phải ngẫu nhiên. Trên eval normal, ba seed gần như không đổi (859177 −0.0014, 583074 +0.0001, 185669 +0.0070), phần giảm dồn hết vào seed 900580 (0.6901 → 0.6511, AssA 0.7054 → 0.6176). Ở eval dense, IDSW giảm 25.25 → 20.5 nhờ seed 859177 (29 → 20) và 185669 (50 → 40), nhưng HOTA gần như không đổi (+0.0007).
  4. **Bằng chứng từ `diagnose`** (cấu hình C, `results/diagnose_tuning_events.csv`): trong 50 lần đổi ID chỉ có 12 lần thuộc nhóm gap 2–10 bước, là nhóm duy nhất ORU có thể tác động. 28 lần có gap 1 (ORU không chạy). 10 lần có gap ≥ 11 bước (11, 13, 34, 38, 43, 62, 67, 69, 79, 153); trừ lần gap 11 vừa chạm giới hạn, các lần còn lại đều vượt `max_age` 10 nên track cũ đã bị xoá trước khi ORU kịp chạy. Tóm lại, ORU cài đúng thuật toán nhưng trong cảnh này có rất ít chỗ để nó sửa lỗi ID, còn tác dụng phụ (P quá tự tin, khoá nhầm xe) thì xảy ra ở mọi lần track quay lại sau 1 scan.

## 7. Metric

Thí nghiệm C (tuning, normal): so `n_init 1 · max_age 40` với mặc định `n_init 3 · max_age 10`.

| | MOTA | IDF1 | HOTA | AssA | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| n_init 3 · max_age 10 | 0.6508 | 0.7593 | 0.6473 | 0.6789 | 5.0 | 5.5 | 1018.75 |
| n_init 1 · max_age 40 | **0.6583** | 0.6970 | 0.6062 | 0.5805 | 24.25 | 72.75 | 916.25 |

Ở đây MOTA cho thấy `n_init 1 · max_age 40` tốt hơn, trong khi IDF1 (−0.062) và HOTA (−0.041) lại cho thấy nó tệ hơn hẳn. Lý do là MOTA = 1 − (FN + FP + IDSW)/GT chỉ đếm số sự kiện lỗi. FN giảm 102.5, còn FP + IDSW chỉ tăng 86.5, nên tổng lỗi giảm và MOTA tăng. Mỗi lần đổi ID chỉ bị trừ 1 lần, dù ID sai đó kéo dài bao lâu. IDF1 và AssA (trong HOTA) thì xét xem ID có đúng trên toàn bộ quỹ đạo không: một track "ma" sống 4 s rồi nuốt nhầm xe khác sẽ bị tính sai ở tất cả các khung sau đó (AssA 0.6789 → 0.5805). Vì vậy IDF1 và HOTA phạt nặng đúng loại lỗi mà max_age dài gây ra. Ở D cũng có trường hợp tương tự: trên eval normal, ORU làm MOTA tăng 0.6397 → 0.6448 nhưng HOTA giảm 0.6381 → 0.6297 (AssA 0.6624 → 0.643).

## 8. Bonus · ORU (oru_reupdate)

- `oru_reupdate` qua cả 2 test bonus (`test_bonus_oru_follows_virtual_trajectory`, `test_bonus_oru_fixed_values`). Cách làm: quay về trạng thái đã lưu ngay sau lần update cuối (`x_last`, `P_last`), rồi lặp `i = 1..gap`, mỗi bước `kf_predict` rồi `kf_update` với phép đo ảo `z_i = z_last + (z_new − z_last)·i/gap`, dùng R của phép đo mới cho mọi bước.
- Tôi bật `oru: true` trong D, đo trên tuning (HOTA normal 0.6493, dense 0.6039) rồi chạy eval một lần (HOTA normal 0.6297, dense 0.5867; IDSW normal 6.5, dense 20.5; IDF1 normal 0.7372, dense 0.6965). Số chi tiết và giải thích ở mục 6.
- **Vì sao không giúp** (trả lời câu gợi ý "quãng bị che thực tế dài bao nhiêu bước?"): đa số trường hợp chỉ thiếu 1 bước phép đo (gap = 2, chiếm 74 % số lần ORU chạy), và 96 % có gap ≤ 4, tức mất dấu tối đa 0.3 s. Theo tôi hiểu, ORU trong OC-SORT nhắm tới những quãng che dài, khi vận tốc predict đã trôi xa và ước lượng lúc bắt lại bị lệch nhiều. Với quãng chỉ 1–3 scan, một lần update bình thường đã sửa được gần hết, nên ORU chỉ còn để lại tác dụng phụ: P quá tự tin và hợp thức hoá các lần ghép nhầm. Còn những quãng che dài thật sự (xe buýt dừng 7 s ≈ 70 bước) thì không tới được ORU vì `max_age 10` đã xoá track. Muốn ORU có ích trong cảnh này thì phải tăng `max_age`, nhưng thí nghiệm C cho thấy max_age 40 với σa 8 gây nhiều ghép nhầm, nên có lẽ cần thêm một gate chặt hơn cho các track đang coast.
