# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Trần Anh Khôi · **MSSV:** 2A202603422 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4o-mini`, `MODEL_FAST=gpt-4o-mini`
Chạy 1 lần ngày 2026-12-01, 25 câu hỏi. Giá niêm yết 0.15 / 0.60 USD cho 1M token vào / ra.

## 0. Đọc repo
 
1. **Công bằng:** mọi hệ thống trả lời cùng 25 câu, dùng cùng generator và cùng judge. `run_one` (`benchmark.py:97-109`) reset usage trước khi hệ thống chạy và đọc lại ngay sau đó, nên judge không bị tính vào chi phí. **Thread song song:** bộ đếm là `threading.local`. `llm.imap` (`llm.py:84-99`) chạy mỗi việc trong một worker, và worker gọi `_merge(parent, child)` (`llm.py:73`) để cộng usage của nó vào thread đã gọi `imap`. Benchmark chạy mỗi cặp (hệ thống, câu) trong một worker (`benchmark.py:135`), nên mỗi dòng có usage riêng. `extract_triples` và `page_notes` cũng cộng dồn như vậy khi build index.
2. **Metadata:** `url, title, section, prev, next, links, symbols`. Agent dùng `links` trong `follow_links`. Graph dùng `links` cho cạnh `LINKS_TO`, `next` cho `NEXT`, và `symbols` cho `MEMBER_OF`/`MENTIONS`. Các cạnh này thuộc lớp deterministic, không cần gọi LLM.
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. *Dự đoán:* flat RAG sẽ thua ở multi_hop, cross_component và conflict. Mục 7 cho thấy dự đoán này **sai**.
## 1. Khám phá corpus
 
| Section | Trang | Section | Trang | Section | Trang |
|---|---|---|---|---|---|
| timeline-js | 24 | installing | 10 | about | 5 |
| timeline-react | 21 | basics | 8 | graph-nexus | 3 |
| examples | 13 | best-practices | 7 | site | 1 |
| features | 12 | integrations | 6 | **Tổng** | **110** |
 
**Dài nhất:** `graph-nexus-timeline-js-api` (41 246 ký tự). **Ngắn nhất:** `examples-teammessages` (105 ký tự). **Gần trùng:** 16 cặp (Jaccard ≥ 0.5), cặp nào cũng là `timeline-react-X` ↔ `timeline-js-X`. **Top symbol:** `Chart.load` 12 trang, `Chart.layout` 10, `Chart.foreground` 8.
 
**Nhận xét:** chunk của 16 cặp JS/React gần trùng không cho biết nó thuộc framework nào, và độ dài trang chênh nhau ~400 lần. Thông tin rải trên nhiều trang và có chỗ nói ngược nhau: dependency của PDF export nằm trên ≥ 6 trang (q11), nên top-6 khó lấy đủ cả hai phía.
 
## 2. Chunking, BM25, flat RAG
 
| Câu | Gold page | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|
| q06 | centrality, self-links | rank 2 (2/2 trang) | **rank 1** (2/2) |
| q07 | graph-centrality | **rank 1** | rank 2 |
| q09 | combos, map-mode | rank 2 (1/2) | **rank 1** (1/2) |
| q10 | map-mode, 3d-view | rank 3 (1/2) | **rank 1** (1/2) |
| q11 | security, pdf-export, third-party-libs | rank 2 (2/3) | **rank 1 (3/3)** |
| q13 | timeline-js-migration | rank 2 | **rank 1** |
| q18 | deprecation-process, upgrading | **rank 2** (1/2) | rank 4 (1/2) |
 
Cả hai cách đều có Hit@6 = 23/23, và 16 câu còn lại đều rank 1 ở cả hai. Vì vậy khác biệt chỉ nằm ở thứ hạng: `heading` xếp gold cao hơn ở 5 câu (q06, q09, q10, q11, q13), thấp hơn ở 2 câu (q07, q18), và chỉ `heading` lấy đủ cả hai phía mâu thuẫn ở q11. **Breadcrumb** (`Section > Page > Heading`) gắn tên trang vào mọi chunk. Nhờ vậy chunk nằm sâu trong trang API dài vẫn khớp từ khóa chủ đề, và chunk `timeline-js-X` phân biệt được với `timeline-react-X`. **Tách camelCase** (`setProperties` → `set`, `properties`) giúp câu hỏi viết bằng ngôn ngữ thường khớp được tên API.
 
## 3. Agentic loop
 
| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 | 1 | search → answer | `answer` |
| (phải `follow_links`) | — | không có ví dụ thật | — |
| q23 | 2 | search → search("Why do combos…") → search("why do combos…") | `stuck` (0.5; flat 1) |
| q24 | 3 | search × 4, hai query cuối trùng nhau ("commercial Nexus license pricing") | `stuck` |
 
Cả 25 câu chỉ dùng `search`; 20 câu dừng ở bước 1, 5 câu vì `stuck`. Ở q10 và q11, agent tự ghi `sufficient=False` mà vẫn trả lời luôn. Ở q23 và q24, agent lặp lại query trước gần như nguyên văn (q23 chỉ khác chữ hoa), dù prompt có dòng "Never repeat a previous action". Ở q23, query lặp không thêm bằng chứng nhưng cũng không gây ra lỗi. Trang agent đã có ghi đúng đáp án (`basics-combos`:115 "'lens' (the default for circular combos), 'concentric', …"), vậy mà agent vẫn chọn "concentric", từ đứng ngay sau "lens". Đây là lỗi generation. **So với flat:** 2.2 lời gọi LLM so với 1.0, 1 929 / 99 token so với 1 000 / 64, độ trễ và chi phí đều ×1.86. Accuracy lại thấp hơn (90% so với 94%).
 
## 4. Compiled wiki
 
- **Chi phí index:** 124 lời gọi, 177 872 token vào / 29 579 token ra, $0.0444.
- **Mâu thuẫn q11 bị làm phẳng.** `features-pdf-export` ghi "Dependencies: None. The PDF writer is built into Nexus", còn `about-security`, `third-party-libraries` và `installing-upgrading` đều nói PDF export cần PDFKit. Bài `wiki/export.md` dòng 7 chỉ giữ phía thứ nhất, nên wiki là hệ duy nhất trả lời "không cần dependency".
- **Dòng 3 của `_lint.md`:** `` - **3d-view**: CONFLICT: "Map mode remains always 2D, ignoring the `view3d` option." [graph-nexus-features-3d-view] vs "3D view lays the network out in depth." [examples-centrality] ``. Đây là **báo nhầm**: `examples-centrality` chỉ mô tả nút 3D của một ví dụ, không nói gì về map mode. Mâu thuẫn giả này lọt vào bài wiki, khiến wiki trả lời q10 kiểu "there is a conflict…" và chỉ được 0.5.
- **Dòng 11:** `- **frameworks**: CONFLICT: "Nexus has no runtime dependencies" […] versus "Nexus includes extra dependencies for map mode and PDF export" […].` Dòng này chạm tới mâu thuẫn thật nhưng quá chung, không chỉ ra trang `pdf-export`.
- **Tổng 17 dòng:** 3 dòng đúng (9, 11, 13, cùng về dependency); 14 dòng báo nhầm (hai câu cùng nghĩa, hai tính năng khác nhau, hai phương án bổ sung, hoặc thay đổi theo phiên bản).
## 5. Knowledge graph
 
1 193 node, 4 700 cạnh. Chi phí: 105 lời gọi, 120 226 / 58 048 token, $0.0529. Node: Symbol 266, Value 236, Feature 148, Option 121, Page 110, Method 101, các loại khác 211.
 
- **deterministic (1 242 cạnh):** MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95.
- **llm (1 002):** CONFIGURED_BY 362, REQUIRES 174, PART_OF 154, DEFAULT_IS 151, ALTERNATIVE_TO 58, INCOMPATIBLE_WITH 43, IGNORES 38, REPLACED_BY 22.
- **derived (2 456):** MENTIONED_IN 1 380, RELATED 1 076.
- **Tỉ lệ bị loại:** sai ontology 0.7% (7/1 019 triple), sai evidence 1.0% (10/1 019).
- **3 triple hữu ích nhất** (evidence nói đúng về cả hai đầu):
  - `view3d IGNORES map mode`: trả lời trọn q10.
  - `degrees function IGNORES self links` (cùng với `centrality metrics IGNORES self links`): trả lời q06.
  - `chart.serialize INCOMPATIBLE_WITH aggregateLinks`: trả lời nửa đầu q16.
- **Triple sai lọt qua bộ lọc:** `chart.foreground PART_OF Advanced node styles`, evidence "The right node design shows any type or amount of data clearly." Câu này có thật trên trang nhưng không nhắc gì tới `foreground`. Lý do lọt: `evidence_ok` chỉ kiểm tra câu evidence có trên trang hay không, không kiểm tra câu đó có nói về head/tail. Cùng gốc lỗi, 8 triple bị gắn `selfLinks` sai chỗ, ví dụ `chart.export CONFIGURED_BY selfLinks` với evidence "the PDF writer is built into Nexus…". Vì thế phía "không cần dependency" của q11 không có triple đúng nào, còn phía PDFKit có ít nhất 4. Đếm thô, ~12% triple (116/1 002) có evidence không chứa từ nào của head hay tail.
## 6. GraphRAG
 
- **q11:** subgraph (HUB_DEGREE=40) có 218 node, chứa đủ các trang của cả hai phía. Context của graph trùng 4/6 trang với top-6 của flat (`about-security`, `third-party-libraries`, `basics-architecture`, `features-pdf-export`), và thêm 2 trang không liên quan. Context đã có trang của hai phía mà cả ba hệ vẫn chỉ trả lời "requires PDFKit" (0.5). Lỗi nằm ở generation, và graph chỉ có triple cho một phía (mục 5).
- **Bỏ hub cut-off:** subgraph tăng từ 218 lên **606 node**, và số node Page từ 51 lên 92/110. Nhưng context, 6 đoạn được chọn và câu trả lời giống hệt, vì đầu ra bị chặn bởi `MAX_FACTS=40` / `MAX_PAGES=6`. Cut-off chỉ giảm khối lượng duyệt (mới kiểm trên 1 câu).
## 7. Benchmark
 
| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 2.06 | 1.0 | 52 / 74 | 0.0001 | 0 |
| flat | 94% | 93% | 1.83 | 1.0 | 1000 / 64 | 0.0002 | 0 |
| agentic | 90% | 92% | 3.40 | 2.2 | 1929 / 99 | 0.0003 | 0 |
| wiki | 84% | 90% | 1.30 | 1.0 | 966 / 33 | 0.0002 | 0 |
| graph | 92% | 90% | 1.77 | 1.0 | 2548 / 63 | 0.0004 | 0 |
| hybrid | 92% | 98% | 1.91 | 1.0 | 2667 / 64 | 0.0004 | 0 |
 
**Sau chấm lại** (7.4). Cột bonus ghi judge→chấm lại; n: single 13, multi 4, cross 3, conflict 1, aggr. 2.
 
| system | judge | chấm lại | bonus /8 | single | multi | cross | confl. | aggr. |
|---|---|---|---|---|---|---|---|---|
| flat | 94% | **96%** | 7.5→7.5 | 12.5 | 4 | 3 | 0.5 | 2 |
| agentic | 90% | 94% | 7.0→7.0 | 12.5 | 3.5 | 3 | 0.5 | 2 |
| wiki | 84% | **44%** | 6.0→3.0 | 6 | 2 | 0.5 | 0.5 | 0 |
| graph | 92% | 90% | 7.5→6.5 | 12.5 | 4 | 2 | 0.5 | 1.5 |
| hybrid | 92% | 92% | 7.5→7.5 | 12.5 | 4 | 3 | 0.5 | 1 |
 
1. **Hệ thắng theo loại câu:** flat thắng hoặc hoà ở mọi loại. Ở nhóm bonus, judge cho flat, graph và hybrid cùng 7.5/8, nên **không có bonus**. Sau chấm lại, graph tụt xuống 6.5 vì từ chối q14. Retrieval của flat đã đủ tốt (Hit@6 = 23/23), graph không còn chỗ để bù. Hybrid sai q07 (aggregation) vì nói Betweenness không dùng hướng link, trái với `graph-centrality` dòng 36. Wiki đứng cuối, chủ yếu vì **từ chối 11/23 câu có đáp án**.
2. **Recall chỉ giải thích được một phần:** hybrid có recall cao nhất (98%) mà accuracy chỉ 92%. Recall 90% của wiki đo trên các trang mà chunk wiki trích dẫn, không phải nội dung generator đọc. Ví dụ q07: `graph-analysis.md` (dòng 9–10) chỉ còn mô tả lấy từ `examples-centrality`; thông tin về hướng link đã mất lúc compile. Các trường hợp recall = 1 mà vẫn sai khác: q11 ở mọi hệ, q19 ở graph/hybrid, q23 ở agentic (mục 3).
3. **Điểm hoà vốn:** $N^* = C_{idx} / (c_{flat} - c_{sys})$, chỉ tồn tại khi $c_{sys} < c_{flat}$.
   - **Wiki:** 0.0444 / (0.000188 − 0.000165) ≈ **1 930 câu**. Nhưng wiki rẻ chủ yếu vì từ chối (7 token ra) và kém flat 10–52 điểm, nên con số này vô nghĩa.
   - **Graph / hybrid:** $c$ = 0.000420 / 0.000438, lớn hơn $c_{flat}$, nên **không bao giờ hoà vốn**.
4. **Kiểm tra tay 5 câu: đồng ý với judge 2/5.** Tôi chấm theo thang `benchmark.py:52-62`, đối chiếu với trang gold, và cho điểm trước khi xem điểm judge. Ký hiệu: điểm judge → điểm tôi chấm.
   - **q07 hybrid: 0 → 0 (đồng ý).** Câu trả lời nói ngược ý chính về Betweenness (dòng 36), nặng hơn mức 0.5 và nhất quán với closed_book q07 (cũng bị chấm 0). Lý do judge chỉ đúng một phần: nó coi cả ý EigenCentrality là sai, trong khi ý đó đúng (dòng 60).
   - **q07 wiki: 0 → 0 (đồng ý).** Wiki từ chối một câu có đáp án. Với context nhận được thì từ chối là hợp lý, vì bài wiki đã mất thông tin về hướng link (7.2).
   - **q21 agentic: 0.5 → 1.** Cả 17 ngôn ngữ đều khớp `webgl` dòng 85. Tiêu chí "too many" không có trong thang, và các hệ khác trả lời cùng nội dung đều được 1.
   - **q12 graph: 0.5 → 1.** Câu về font icons có nguyên văn trên `pdf-export` ("Font icons are text too…"). Judge đã trừ điểm thông tin thêm nhưng đúng.
   - **q19 flat: 0.5 → 1.** `import GraphNexus, * as kl` trùng `upgrading` dòng 101, và câu "forward compatible" trùng dòng 116. Cả hai lý do judge đưa ra đều sai.
   **Các kiểu lỗi của judge:** **(a)** trừ điểm thông tin đúng nhưng nằm ngoài expected (q12, q19); **(b)** dùng tiêu chí ngoài thang, chấm không nhất quán giữa các hệ (q21); **(c) lỗi hệ thống:** 11 dòng (10 của wiki, 1 của graph q14) trả lời "does not cover" ở câu có đáp án mà vẫn được 1, vì judge áp luật của câu unanswerable (prompt judge không cho biết loại câu); **(d)** dễ dãi: q03 thiếu "force-directed", q09 không câu nào nêu "combos cannot be opened in map mode" (đã đọc lại cả 6 câu), vậy mà vẫn được 1.
   Bảng "sau chấm lại" sửa lỗi (c) và 4 dòng 0.5 → 1 (ba dòng trên và q19 agentic); lỗi (d) chưa sửa. **Thiên lệch do dùng cùng `gpt-4o-mini`:** judge chấm theo kiến thức sẵn có của model chứ không theo tài liệu. Ví dụ ở q19, judge đòi `import * as Nexus`, đúng kiểu cú pháp closed_book tự bịa ra.
**Giới hạn:** 25 câu, chạy 1 lần; chênh 0.5 câu (2 điểm %) giữa các hệ đầu bảng nằm trong nhiễu. Judge chỉ khớp chấm tay 2/5 câu, và bảng chấm lại do một người chấm. Giá token là giá niêm yết, chưa tính prompt-cache discount.
 
## 8. Khuyến nghị
 
> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG chunk theo heading, có breadcrumb, BM25 tách camelCase** vì nó có accuracy cao nhất (94% theo judge, 96% sau chấm lại), chỉ 1 lời gọi LLM, $0.000188/câu, 1.83 s và không tốn chi phí index."*
 
Graph và hybrid tốn context gấp ~2.7 lần và chi phí gấp ~2.3 lần mà không chính xác hơn, cũng không bao giờ hoà vốn. Wiki chỉ đạt 44% sau chấm lại, vì mất chi tiết khi compile. Vì lỗi còn lại chủ yếu nằm ở generation (có đủ bằng chứng mà vẫn sai ở q07, q11, q19, q23), tôi sẽ ưu tiên sửa prompt trả lời ("nếu các nguồn mâu thuẫn, nêu cả hai") và dùng một judge tốt hơn, khác họ model và có trang gold trong prompt.