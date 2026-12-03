# Triển khai dual-FD trên FLUX.2 klein với 4× H100

Tài liệu này là quy trình chạy thí nghiệm thật đầu tiên: distill `FLUX.2-klein-base-4B` (nhiều bước)
thành student một bước bằng FD loss dạng đối ngẫu, có nhánh FD dạng đóng chạy song song để đối chứng.
Phần 6 giải thích critic được triển khai thế nào.

> **Trạng thái.** Code đã qua 45 test trên CPU. Toàn bộ chuỗi lệnh ở phần 3 và 4 đã chạy thông trên CPU
> với một pipeline FLUX.2 klein tí hon khởi tạo ngẫu nhiên (`tests/test_flux_workflow.py`), nên phần ghép
> nối giữa các script là đúng. **Chưa từng chạy với trọng số FLUX thật, trên GPU, hay với mixed
> precision.** Mọi con số về VRAM và thời gian trong tài liệu là ước lượng hoặc để trống cho bạn đo. Lần
> chạy đầu có thể lộ lỗi mà test không bắt được; khi đó xem phần 7.

## 0. Dành cho người (hoặc agent) nhận bàn giao

Thứ tự việc cần làm:

1. Giải nén, chạy `pytest` (phần 2). Nếu có test hỏng thì dừng và báo lại, đừng sửa test cho qua.
2. Đưa lên GitHub. Thư mục đã là một repo git, nhánh `main`, chưa có remote:

   ```bash
   gh repo create <tên-repo> --private --source . --remote origin --push
   # hoặc, với một repo rỗng đã tạo sẵn:
   git remote add origin git@github.com:<user>/<tên-repo>.git && git push -u origin main
   ```

   `.gitignore` đã loại `outputs/`, các file `*.pt` và `data/prompts.txt`; không commit ảnh, feature hay
   checkpoint.
3. Chạy phần 3 (bước 0) rồi phần 4 (bước 1) theo đúng thứ tự. Cổng kiểm tra giữa hai bước nằm ở mục 3.4.
4. Báo lại: VRAM đỉnh và thời gian mỗi bước (mục 4), file `critic_check.json`, bảng ở phần 5, và các
   lưới ảnh `samples/step_*.png` của bốn nhánh.

Quy ước khi sửa code: mọi tham số đi qua `configs/*.yaml` và ghi đè dạng `khóa=giá_trị` trên dòng lệnh
(khóa lạ sẽ báo lỗi); không viết cứng đường dẫn hay siêu tham số trong code; thay đổi hành vi thì thêm
test. Những gì chưa có được liệt kê ở phần 9; đừng coi chúng là đã hoạt động.

## 1. Dùng 4 GPU thế nào

Code hiện **chỉ train trên một GPU cho mỗi tiến trình**. Với 4 H100, cách dùng hợp lý cho bản đầu là:

| Việc | Cách dùng 4 GPU |
|---|---|
| Sinh ảnh teacher (nặng nhất ở bước 0) | Chia chỉ số ảnh thành 4 phần, mỗi GPU một phần |
| Train | 4 nhánh thí nghiệm chạy song song, mỗi GPU một nhánh |

Bản đầu cần so nhiều nhánh ở batch nhỏ hơn là cần một nhánh batch lớn, nên cách này không lãng phí.
Thiết kế cho train đa GPU nằm ở mục 6.7, chưa được cài.

## 2. Chuẩn bị

```bash
cd dual-fd-loss
python -m venv .venv && source .venv/bin/activate
pip install -e ".[flux,dev]"
pytest                                   # 45 test, khoảng một phút trên CPU
mkdir -p logs
```

- **Model:** đăng nhập Hugging Face nếu model yêu cầu chấp nhận điều khoản. ID nằm trong
  `configs/flux2_klein.yaml` (`black-forest-labs/FLUX.2-klein-base-4B`). Tải về trước một lần để bốn
  tiến trình ở mục 3.1 không cùng tải song song:
  `huggingface-cli download black-forest-labs/FLUX.2-klein-base-4B`.
- **Prompt:** đặt danh sách vào `data/prompts.txt`, mỗi dòng một prompt. Ảnh thứ i dùng prompt thứ i
  (quay vòng khi hết), nên nên có ít nhất bằng số ảnh tham chiếu (5.000) prompt khác nhau. **4 prompt
  đầu tiên** được dùng làm bộ theo dõi cố định (mục 5), nên chọn 4 prompt đa dạng và dễ nhìn ra lỗi.
- **Biến dùng chung** (các lệnh trong tài liệu viết cho bash):

```bash
CFG=configs/flux2_klein.yaml
REF=outputs/flux2_klein/reference
INIT=outputs/flux2_klein/student_init
# Kích thước chunk cho H100. Chúng chỉ đổi bộ nhớ và tốc độ, không đổi kết quả.
H100="generator.chunk_size=8 generator.decode_chunk_size=4 encoder.chunk_size=16"
```

Các giá trị trong `H100` là phỏng đoán ban đầu cho 80 GB. Xem `nvidia-smi` trong vài bước đầu: còn dư
nhiều thì tăng, bị hết bộ nhớ thì giảm một nửa.

## 3. Bước 0: tập tham chiếu và kiểm tra critic

### 3.1 Sinh ảnh teacher trên 4 GPU

```bash
N=5000; PER=$((N / 4))
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g nohup python scripts/sample_teacher.py --config $CFG \
      --start $((g * PER)) --num $PER --out-dir $REF/images --batch-size 8 \
      > logs/teacher_$g.log 2>&1 &
done
wait
ls $REF/images/*.png | wc -l             # phải ra 5000
```

Teacher chạy 50 bước với guidance 4.0 ở 512×512 (các khóa `teacher_steps`, `teacher_guidance_scale`,
`height`, `width`). Nếu bị ngắt, chạy lại đúng lệnh đó: ảnh đã có sẽ được bỏ qua.

### 3.2 Feature và thống kê

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/extract_features.py --config $CFG --source folder \
    --images-dir $REF/images --out $REF/feats_dinov2.pt encoder.chunk_size=64 &
CUDA_VISIBLE_DEVICES=1 python scripts/extract_features.py --config $CFG --source folder \
    --images-dir $REF/images --encoder heldout --out $REF/feats_clip.pt eval.heldout_encoder.chunk_size=64 &
wait
python scripts/compute_stats.py --features $REF/feats_dinov2.pt --out $REF/stats_dinov2.pt
python scripts/compute_stats.py --features $REF/feats_clip.pt   --out $REF/stats_clip.pt
```

DINOv2 là encoder dùng để train; CLIP là encoder giữ lại chỉ để đánh giá.

### 3.3 Feature của student lúc khởi tạo

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/extract_features.py --config $CFG --source student \
    --num 5000 --out $INIT/feats_dinov2.pt train.batch_size=16 $H100
```

LoRA khởi tạo bằng 0, nên đây là model base bị ép chạy một bước.

### 3.4 Kiểm tra critic trên feature đã cache

```bash
python scripts/check_critic.py --config $CFG --features $INIT/feats_dinov2.pt \
    --epochs 3 --out $INIT/critic_check.json train.batch_size=16
```

Chạy trên CPU, không cần model. `train.batch_size=16` để critic được cập nhật với đúng cỡ batch sẽ dùng
khi train. Cách đọc:

| Dòng in ra | Ý nghĩa | Lành mạnh khi |
|---|---|---|
| `critic_finite` | Critic không phân kỳ | `True` |
| `fd_student` | Student một bước cách teacher bao xa (không gian làm việc) | Chỉ để biết quy mô |
| `fd_after_dual_critic` | FD sau khi dịch feature bằng critic đã học | Nhỏ hơn hẳn `fd_student` |
| `fd_after_closed_form_map` | FD sau ánh xạ dạng đóng (mức tốt nhất của một ánh xạ affine) | Gần 0 |
| `relative_map_error` | Critic lệch bao nhiêu so với ánh xạ dạng đóng | Càng nhỏ càng tốt |
| `critic/eig_max` | Critic phải kéo giãn feature mạnh nhất bao nhiêu lần | Xem ghi chú dưới |

`critic/eig_max` rất lớn nghĩa là feature của student một bước co cụm mạnh ở vài hướng (ảnh mờ, giống
nhau). Khi đó nên cân nhắc bắt đầu từ `generator.flux2_klein.num_steps=4`. Chưa có số liệu thật để chốt
ngưỡng "rất lớn"; hãy ghi lại giá trị này ở lần chạy đầu để làm mốc.

**Chỉ sang bước 1 khi** `critic_finite: True` và `fd_after_dual_critic` nhỏ hơn hẳn `fd_student`.

## 4. Bước 1: bốn nhánh train song song

| GPU | Tên | Khác gì | Trả lời câu hỏi |
|---|---|---|---|
| 0 | `dual` | Critic đối ngẫu, cấu hình mặc định | Nhánh chính |
| 1 | `dual_refresh48` | Thêm 48 mẫu không gradient mỗi bước cho critic | Critic có bị trễ không |
| 2 | `closed_ema999` | FD dạng đóng, EMA 0.999 | Đối chứng theo đúng FD-loss gốc |
| 3 | `closed_ema99` | FD dạng đóng, EMA 0.99 | Đối chứng công bằng hơn nếu 0.999 quá chậm |

Hai nhánh đối chứng là cần thiết: trên bài toán giả, FD dạng đóng nhạy với hệ số EMA.

```bash
COMMON="train.batch_size=16 train.steps=3000 \
        train.warm_start_features=$INIT/feats_dinov2.pt train.warm_start_epochs=3 $H100"

run() {  # run <gpu> <tên> [ghi đè cấu hình...]
  local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu nohup python scripts/train.py --config $CFG $COMMON \
      train.output_dir=outputs/flux2_klein/$name "$@" > logs/$name.log 2>&1 &
}
run 0 dual
run 1 dual_refresh48 train.stat_refresh_batch=48
run 2 closed_ema999  loss.type=closed_form_fd
run 3 closed_ema99   loss.type=closed_form_fd loss.closed_form.ema_decay=0.99
```

`warm_start_features` cho critic học trước trên feature đã cache ở mục 3.3 (khoảng 940 lần cập nhật với
3 lượt qua 5.000 feature ở batch 16), nên nó đã gần đúng ngay từ bước train đầu tiên. Với nhánh dạng
đóng, cùng file đó khởi tạo thống kê EMA.

### Kiểm tra trong 10 phút đầu

1. `tail -f logs/dual.log`: loss và `grad_norm` phải hữu hạn.
2. `nvidia-smi`: ghi lại VRAM đỉnh. Nếu hết bộ nhớ, giảm `generator.decode_chunk_size` trước, rồi
   `generator.chunk_size`.
3. Cột `time` trong `outputs/flux2_klein/dual/train.jsonl` là số giây tính từ lúc bắt đầu, ghi mỗi 10
   bước. Hiệu của hai dòng liên tiếp chia 10 là thời gian mỗi bước; từ đó suy ra tổng thời gian cho
   3.000 bước (cộng thêm 16 lần đánh giá).
4. Mở `outputs/flux2_klein/dual/samples/step_0000000.png`: lưới 4×4, mỗi hàng một prompt với 4 seed.
   Đây là ảnh của student trước khi train.

Ước lượng bộ nhớ, chưa đo: trọng số đóng băng ở bf16 tốn khoảng 2 byte mỗi tham số, tức transformer 4 tỉ
tham số chiếm khoảng 8 GB, cộng thêm text encoder, VAE và hai encoder đánh giá. Phần còn lại là
activation của một chunk ở đoạn nặng nhất, nhiều khả năng là VAE decode.

## 5. Theo dõi và tiêu chí

Mỗi thư mục chạy có `train.jsonl`, `eval.jsonl`, `samples/step_*.png`, `checkpoints/`. Đánh giá chạy mỗi
200 bước. In bảng so sánh các nhánh:

```python
import glob, json

keys = ["fd/heldout_encoder", "diversity/within_prompt_dist", "color/brightness", "critic/eig_max"]
for path in sorted(glob.glob("outputs/flux2_klein/*/eval.jsonl")):
    print(path)
    for row in map(json.loads, open(path)):
        cells = "  ".join(f"{k.split('/')[-1]}={row[k]:.4g}" for k in keys if k in row)
        print(f"  {row['step']:>5}  {cells}")
```

| Chỉ số | Cho biết | Dấu hiệu xấu |
|---|---|---|
| `fd/heldout_encoder` | Chất lượng phân phối, đo bằng encoder không dùng để train | Tăng, hoặc đứng yên trong khi `fd/train_encoder` giảm |
| `diversity/within_prompt_dist` | Đa dạng giữa các seed của cùng một prompt | Tụt về gần 0: sụp theo prompt |
| `color/brightness`, `color/red|green|blue` | Độ sáng và màu của bộ ảnh cố định | Dao động theo bước train |
| `samples/step_*.png` | Nhìn bằng mắt | Các ảnh trong một hàng giống hệt nhau, hoặc mờ xám |
| `critic/eig_max`, `critic/eig_min` | Critic còn phải kéo giãn hay co feature bao nhiêu | Không tiến về 1 |

**Kết luận sau 3.000 bước:**

- **Đối ngẫu thắng:** nó không sụp và không dao động màu ở chỗ nhánh dạng đóng bị, và
  `fd/heldout_encoder` không tệ hơn đáng kể. Bước tiếp: đợt thí nghiệm ở phần 8.
- **Hai bên như nhau:** phần "ổn định" không phải đóng góp riêng của đối ngẫu. Giá trị còn lại nằm ở
  phần mở rộng (bậc cao, theo prompt); chuyển thẳng sang đó.
- **Đối ngẫu thua rõ:** so `dual` với `dual_refresh48`. Nếu bản có refresh tốt hơn hẳn thì critic đang bị
  trễ; xem mục 6.5 trước khi kết luận.

## 6. Critic được triển khai thế nào

### 6.1 Nó là gì

Critic là một ma trận đối xứng xác định dương $A$ cỡ $k\times k$ và một vector $b$, với $k=256$
(`projection.k`). Tổng cộng khoảng 66 nghìn số ở float64, nằm trên cùng GPU với generator. Nó không phải
mạng nơ-ron và không có optimizer; chi phí bộ nhớ và tính toán không đáng kể so với một bước của FLUX.
Code: `dualfd/losses/dual_fd.py`.

Critic làm việc trong không gian đã chiếu: feature DINOv2 được trừ mean của teacher, chiếu lên 256 hướng
chính của covariance teacher và làm trắng (`dualfd/projection.py`). Ở đó feature teacher có mean 0 và
covariance $I$.

### 6.2 Nó nằm ở đâu trong một bước train

`Trainer.train_step` (`dualfd/trainer.py`) làm năm việc theo thứ tự:

1. Sinh batch, decode, lấy feature, tất cả không gradient.
2. **Cập nhật critic** bằng feature vừa có (cộng thêm mẫu refresh nếu bật).
3. Tính loss và gradient theo feature. Bước này chỉ là đại số trên $A,b$, không qua mạng nào.
4. Truyền gradient ngược qua encoder rồi qua VAE decoder, từng chunk.
5. Chạy lại generator có gradient và cập nhật LoRA.

### 6.3 Quy tắc cập nhật

Với $m$ và $M$ là mean và moment bậc hai của các feature $x_i$ trong batch:

$$
A\leftarrow A-\frac{\eta}{2}\big(A\,M\,A-(I+bb^\top)\big),\qquad b\leftarrow b-\eta\,(b+A\,m)
$$

Điểm dừng là $A\,\Sigma_g\,A=I$ và $b=-A\,m$: ánh xạ $x\mapsto Ax+b$ đưa feature student về đúng mean và
covariance của teacher. Loss của generator là

$$
\mathcal L=\frac1B\sum_i\tfrac12\big\lVert x_i-\mathrm{sg}(A\,x_i+b)\big\rVert^2
$$

và gradient của nó theo feature bằng một nửa gradient của FD (có test kiểm tra).

Ba lớp bảo vệ trong mỗi lần cập nhật:

| Cơ chế | Khóa cấu hình | Tác dụng |
|---|---|---|
| Vùng tin cậy | `loss.dual.max_rel_step` (0.05) | Mỗi bước $A$ đổi tối đa 5% |
| Giữ xác định dương | luôn bật | Bước nào làm $A$ mất xác định dương thì bị chia đôi cho tới khi hợp lệ |
| Kẹp trị riêng | `loss.dual.eig_clip` (mặc định tắt) | Giữ trị riêng của $A$ trong $[1/c, c]$ |

### 6.4 Khởi tạo và warm start

- **Khởi tạo** $A=I,\ b=0$: đích trùng với chính điểm đó, nên gradient ban đầu bằng 0 và student không
  bị đẩy bừa.
- **Warm start** (`train.warm_start_features`): critic học trước trên feature student đã cache. Trên bài
  toán giả, critic cần nhiều lần cập nhật mới bám kịp khi xuất phát xa, nên không nên bỏ bước này.
  Số lần cập nhật là `warm_start_epochs × số feature / batch_size`.

### 6.5 Giữ critic theo kịp generator

Mỗi bước train critic được cập nhật đúng một lần. Điểm yếu đã thấy trên bài toán giả là critic bị trễ khi
số bước ít. Ba nút chỉnh, theo thứ tự nên thử:

| Nút | Khóa | Giá phải trả |
|---|---|---|
| Cho critic nhiều mẫu hơn mỗi bước | `train.stat_refresh_batch` | Thêm lượt sinh không gradient |
| Bước critic lớn hơn | `loss.dual.critic_lr` (0.03) | Critic nhiễu hơn |
| Warm start lâu hơn | `train.warm_start_epochs` | Vài giây |

Cách nhận ra critic bị trễ: `fd/working_space` đứng yên trong khi `critic/eig_max` vẫn đang thay đổi
mạnh, hoặc `dual_refresh48` tốt hơn hẳn `dual`.

### 6.6 Đọc chẩn đoán của critic

Các số này được ghi vào `eval.jsonl` mỗi lần đánh giá:

| Chỉ số | Đọc thế nào |
|---|---|
| `critic/eig_max` | Lớn hơn 1: có hướng mà student trải hẹp hơn teacher, critic đang kéo giãn. Đây là thước đo trực tiếp của mức co cụm ở hướng tệ nhất |
| `critic/eig_min` | Nhỏ hơn 1: có hướng student trải rộng hơn teacher |
| `critic/b_norm` | Độ lệch mean còn lại |
| `critic/clipped_step_frac` | Tỉ lệ bước bị vùng tin cậy cắt. Gần 1 kéo dài nghĩa là `critic_lr` quá lớn so với `max_rel_step` |

Khi student khớp teacher, cả hai trị riêng tiến về 1 và `b_norm` về 0. Trạng thái critic được lưu trong
checkpoint cùng LoRA và optimizer; `train.resume=<đường dẫn>` khôi phục cả ba.

### 6.7 Train đa GPU (thiết kế, chưa cài)

Nếu sau này cần một nhánh dùng cả 4 GPU, critic cần được giữ đồng bộ giữa các tiến trình:

```text
mỗi rank:   feature của batch cục bộ (không gradient)
tất cả:     all_gather feature của mọi rank
mỗi rank:   cập nhật critic bằng CÙNG tập feature đã gom
            (phép cập nhật tất định, nên A và b giống nhau trên mọi rank)
mỗi rank:   loss = trung bình trên batch cục bộ, backward cục bộ
DDP:        lấy trung bình gradient LoRA giữa các rank rồi cập nhật
```

Hai điểm phải đúng: mọi rank dùng cùng một tập feature đã gom để cập nhật critic, và loss lấy trung bình
trên batch cục bộ (DDP đã lấy trung bình giữa các rank, chia thêm cho batch toàn cục sẽ làm gradient nhỏ
đi 4 lần). Phần này chưa được viết và chưa được test.

### 6.8 Mở rộng critic

- **Bậc 3 và 4** (đã có, mặc định tắt): `loss.higher_order.enabled=true`. Cần `data.reference_features`,
  đã được đặt sẵn trong config. Trên bài toán giả có dữ liệu nằm trên đa tạp ít chiều, nó giảm sai số bậc 3
  rõ rệt và bậc 4 chưa kết luận được; trên bài toán giả dạng hỗn hợp Gauss thì không thấy tác dụng.
- **Theo prompt** (chưa có): cho $b$ phụ thuộc embedding prompt. Chỗ sửa là `DualFDLoss._targets` và
  `_update`, cùng với việc truyền điều kiện từ `Trainer.train_step` xuống loss.

## 7. Khi gặp sự cố

| Hiện tượng | Thử theo thứ tự |
|---|---|
| Hết bộ nhớ GPU | Giảm `generator.decode_chunk_size`, rồi `generator.chunk_size`, rồi `encoder.chunk_size`. Kết quả không đổi |
| Ảnh đen hoặc NaN | Chạy float32: `generator.flux2_klein.weights_dtype=fp32 train.autocast=none`. Trên H100 80 GB nhiều khả năng vẫn vừa (chưa đo) |
| Sụp sớm (ảnh trong một hàng giống nhau, mờ xám) | `loss.dual.eig_clip=4`; giảm `train.lr` xuống `3e-6`; bắt đầu từ `generator.flux2_klein.num_steps=4` |
| Màu hoặc độ sáng dao động | So với hai nhánh đối chứng; thử `loss.lagged=true`; giảm `loss.dual.critic_lr` |
| Critic bị trễ | Mục 6.5 |
| `check_critic.py` báo `fd_student` cực lớn | Student một bước quá xa teacher; train với `num_steps=4` trước |
| Lỗi ở `sample_teacher.py` hoặc adapter FLUX | Phần này chưa chạy với model thật; gửi lại log lỗi |

`eig_clip` làm hội tụ chậm hẳn trên bài toán giả, nên chỉ bật khi thật sự thấy sụp.

## 8. Đợt thí nghiệm thứ hai

Sau khi có kết quả đợt đầu, mỗi GPU lại chạy một biến thể của nhánh tốt nhất:

| Biến thể | Ghi đè |
|---|---|
| Thêm bậc 3 và 4 | `loss.higher_order.enabled=true` |
| Batch nhỏ hơn | `train.batch_size=4 train.steps=12000` (giữ nguyên tổng số mẫu) |
| Ít hướng hơn hoặc nhiều hướng hơn | `projection.k=128` hoặc `projection.k=512` |
| Student 4 bước | `generator.flux2_klein.num_steps=4` |

Để chứng minh luận điểm về đa dạng theo prompt, cần thêm một lượt đánh giá riêng: nhiều prompt, mỗi prompt
8 seed, đo bằng Vendi, LPIPS, DINOv2 và DreamSim như bài Posterior Matching Distillation. Bộ theo dõi 4 prompt × 4 seed
trong lúc train chỉ đủ để phát hiện sụp, không đủ làm số liệu cho paper. Lượt đánh giá đó chưa có trong
repo.

## 9. Chưa có hoặc chưa kiểm chứng

- Chạy với trọng số FLUX thật, GPU, mixed precision; đo VRAM và tốc độ.
- Train đa GPU trong một tiến trình.
- Critic theo prompt; critic học được vượt bậc hai.
- Lượt đánh giá đa dạng theo prompt ở quy mô paper.
- Xuất LoRA theo định dạng của diffusers.
