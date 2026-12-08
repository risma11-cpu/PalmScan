import io
import torch
import torchvision
from flask import Flask, render_template, request, jsonify
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__, template_folder='.')

# Muat model terbaik hasil training YOLOv8
model = YOLO('best.pt')

# Database informasi lengkap & rekomendasi tindakan tiap kelas
INFO_KEMATANGAN = {
    'mentah': {
        'judul': 'Buah Mentah (Unripe)',
        'warna': '#22c55e',  # Hijau
        'badge': 'Belum Siap Panen',
        'ciri_fisik': 'Buah berwarna hitam pekat atau ungu gelap menyeluruh, permukaan kulit masih keras, dan belum ada buah yang memberondol (lepas dari tandan).',
        'kandungan': 'Kadar rendemen minyak (CPO) sangat rendah (<12%), kandungan air dan getah masih sangat tinggi.',
        'rekomendasi': 'Jangan dipanen. Biarkan tandan tetap di pohon hingga warna kulit berubah menjadi oranye-kemerahan dan mulai memberondol.'
    },
    'mengkal': {
        'judul': 'Buah Mengkal (Underripe)',
        'warna': '#eab308',  # Kuning
        'badge': 'Hampir Matang',
        'ciri_fisik': 'Warna kulit buah mulai bergradasi dari hitam keunguan pada bagian pangkal menjadi kemerahan atau oranye pada bagian ujung, baru terdapat sedikit brondolan alami.',
        'kandungan': 'Kadar minyak mulai terbentuk (sekitar 14%–18%), namun belum mencapai titik rendemen maksimal.',
        'rekomendasi': 'Tunda panen selama 3–7 hari ke depan hingga seluruh buah berubah warna menjadi oranye-merah cerah dan jumlah brondolan mencukupi.'
    },
    'matang': {
        'judul': 'Buah Matang Optimal (Ripe)',
        'warna': '#f97316',  # Oranye-Merah
        'badge': 'Siap Panen (Ideal)',
        'ciri_fisik': 'Warna kulit buah merah-oranye cerah merata, terdapat brondolan segar yang jatuh secara alami di piringan pohon.',
        'kandungan': 'Kadar rendemen minyak (CPO) maksimal (22%–26%) dengan kadar Asam Lemak Bebas (ALB/FFA) rendah (<3%).',
        'rekomendasi': 'Segera panen dan kirim ke Pabrik Kelapa Sawit (PKS) dalam waktu maksimal 24 jam untuk menjaga kualitas CPO terbaik.'
    },
    'lewat matang': {
        'judul': 'Buah Lewat Matang (Overripe)',
        'warna': '#ef4444',  # Merah Tua
        'badge': 'Segera Olah (Prioritas)',
        'ciri_fisik': 'Warna buah merah tua kusam, sebagian besar buah bagian luar sudah memberondol dan kelopak tandan mulai mengering.',
        'kandungan': 'Kadar minyak tinggi, namun kadar Asam Lemak Bebas (ALB/FFA) meningkat tajam (>5%) yang menurunkan mutu minyak.',
        'rekomendasi': 'Segera kutip seluruh brondolan dan prioritaskan pengolahan langsung di pabrik agar kenaikan ALB tidak semakin parah.'
    }
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar yang diunggah'}), 400

    file = request.files['image']
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    width, height = img.size
    img_area = width * height

    conf_thresh = float(request.form.get('conf', 0.14))

    all_boxes = []
    all_scores = []
    all_cls = []

    # 1. Pemindaian gambar penuh (untuk tandan ukuran besar/normal)
    res_full = model.predict(
        img, conf=conf_thresh, iou=0.50, imgsz=1280, agnostic_nms=True, augment=True, verbose=False
    )[0]
    for box in res_full.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        all_boxes.append([x1, y1, x2, y2])
        all_scores.append(float(box.conf[0]))
        all_cls.append(int(box.cls[0]))

    # 2. Pemindaian Grid Slicing 2x2 overlapping (zoom otomatis ke bagian tengah tumpukan)
    x_ranges = [(0, int(width * 0.60)), (int(width * 0.40), width)]
    y_ranges = [(0, int(height * 0.60)), (int(height * 0.40), height)]

    for x_start, x_end in x_ranges:
        for y_start, y_end in y_ranges:
            tile = img.crop((x_start, y_start, x_end, y_end))
            res_tile = model.predict(
                tile, conf=max(conf_thresh, 0.16), iou=0.50, imgsz=640, agnostic_nms=True, verbose=False
            )[0]
            for box in res_tile.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                gx1, gy1 = bx1 + x_start, by1 + y_start
                gx2, gy2 = bx2 + x_start, by2 + y_start

                # Cegah kotak raksasa yang membungkus satu blok tumpukan sekaligus
                box_area = (gx2 - gx1) * (gy2 - gy1)
                if box_area / img_area > 0.55:
                    continue

                all_boxes.append([gx1, gy1, gx2, gy2])
                all_scores.append(float(box.conf[0]))
                all_cls.append(int(box.cls[0]))

    detections = []
    if len(all_boxes) > 0:
        boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
        scores_t = torch.tensor(all_scores, dtype=torch.float32)

        # Gabungkan & hapus kotak ganda dari area overlap menggunakan NMS
        keep_idx = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=0.42)

        for idx in keep_idx:
            i = int(idx)
            x1, y1, x2, y2 = all_boxes[i]
            conf = round(all_scores[i] * 100, 1)
            label = model.names[all_cls[i]].lower().replace('_', ' ')

            info = INFO_KEMATANGAN.get(label, {
                'judul': label.title(),
                'warna': '#3b82f6',
                'badge': 'Terdeteksi',
                'ciri_fisik': '-',
                'kandungan': '-',
                'rekomendasi': '-'
            })

            detections.append({
                'label': label,
                'confidence': conf,
                'bbox': [x1, y1, x2, y2],
                'info': info
            })

    # Urutkan deteksi berdasarkan tingkat keyakinan tertinggi
    detections.sort(key=lambda x: x['confidence'], reverse=True)

    return jsonify({
        'image_width': width,
        'image_height': height,
        'total_objects': len(detections),
        'detections': detections
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)