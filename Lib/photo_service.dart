import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:google_mlkit_selfie_segmentation/google_mlkit_selfie_segmentation.dart';
import 'package:image/image.dart' as img;
import 'package:path_provider/path_provider.dart';

class DocType {
  final String name;
  final int w, h, maxKb;
  final double head; // head height as a share of photo height
  const DocType(this.name, this.w, this.h, this.head, this.maxKb);
}

const docTypes = [
  DocType('Indian Passport (35×45 mm)', 630, 810, 0.75, 250),
  DocType('US Passport (2×2 in)', 600, 600, 0.60, 240),
  DocType('Stamp size (20×25 mm)', 236, 295, 0.72, 100),
];

class PhotoResult {
  final Uint8List jpg;
  final List<String> warnings;
  PhotoResult(this.jpg, this.warnings);
}

Future<PhotoResult> makePhoto(String path, DocType doc, bool whiten) async {
  var src = img.decodeImage(await File(path).readAsBytes());
  if (src == null) throw 'Ee photo open avvaledu. JPG leda PNG ivvandi.';
  src = img.bakeOrientation(src);
  if (src.height > 2400) src = img.copyResize(src, height: 2400);

  final dir = await getTemporaryDirectory();
  final tmp = File('${dir.path}/work.jpg');
  await tmp.writeAsBytes(img.encodeJpg(src, quality: 95));
  final input = InputImage.fromFilePath(tmp.path);

  final detector = FaceDetector(
    options: FaceDetectorOptions(
      enableClassification: true,
      performanceMode: FaceDetectorMode.accurate,
    ),
  );
  final List<Face> faces;
  try {
    faces = await detector.processImage(input);
    if (faces.isEmpty) throw 'Face kanipinchaledu. Clear photo ivvandi.';
    if (faces.length > 1) throw 'Okkaru matrame unna photo ivvandi.';

    if (whiten) await _whiteBackground(src, input);
  } finally {
    await detector.close();
    await tmp.delete();
  }

  final f = faces.first;
  final warnings = <String>[];
  if ((f.headEulerAngleY ?? 0).abs() > 8 ||
      (f.headEulerAngleZ ?? 0).abs() > 6) {
    warnings.add('Head vankaraga undi. Straight ga chudandi.');
  }
  if ((f.leftEyeOpenProbability ?? 1) < 0.5 ||
      (f.rightEyeOpenProbability ?? 1) < 0.5) {
    warnings.add('Kallu poorthiga open cheyandi.');
  }

  // ML Kit box is roughly the face; add hair above it to estimate the head.
  final box = f.boundingBox;
  final head = box.height * 1.35;
  final crown = box.top - box.height * 0.3;
  final ch = (head / doc.head).round();
  final cw = (ch * doc.w / doc.h).round();
  final x = (box.center.dx - cw / 2).round();
  final y = (crown - ch * (1 - doc.head) * 0.4).round();
  if (x < 0 || y < 0 || x + cw > src.width || y + ch > src.height) {
    warnings.add('Head chuttu space saripoledu. Konchem dooram nunchi teeyandi.');
  }

  final canvas = img.Image(width: cw, height: ch);
  img.fill(canvas, color: img.ColorRgb8(255, 255, 255));
  img.compositeImage(canvas, src, dstX: -x, dstY: -y);
  final out = img.copyResize(canvas,
      width: doc.w, height: doc.h, interpolation: img.Interpolation.cubic);

  var q = 95;
  var jpg = img.encodeJpg(out, quality: q);
  while (jpg.length > doc.maxKb * 1024 && q > 40) {
    q -= 5;
    jpg = img.encodeJpg(out, quality: q);
  }
  return PhotoResult(jpg, warnings);
}

Future<void> _whiteBackground(img.Image src, InputImage input) async {
  final seg = SelfieSegmenter(
      mode: SegmenterMode.single, enableRawSizeMask: false);
  try {
    final mask = await seg.processImage(input);
    if (mask == null) return;
    for (final p in src) {
      final mx = p.x * mask.width ~/ src.width;
      final my = p.y * mask.height ~/ src.height;
      final a = ((mask.confidences[my * mask.width + mx] - 0.3) / 0.5)
          .clamp(0.0, 1.0);
      p.r = p.r * a + 255 * (1 - a);
      p.g = p.g * a + 255 * (1 - a);
      p.b = p.b * a + 255 * (1 - a);
    }
  } finally {
    await seg.close();
  }
}

/// 4×6 inch sheet at 300 dpi with four copies.
Uint8List printSheet(Uint8List photo, DocType doc) {
  var p = img.decodeJpg(photo)!;
  // Physical print size in pixels at 300 dpi.
  final size = doc.w == 600
      ? const Point(600, 600)
      : doc.w == 236
          ? const Point(236, 295)
          : const Point(413, 531);
  p = img.copyResize(p, width: size.x, height: size.y);
  final sheet = img.Image(width: 1200, height: 1800);
  img.fill(sheet, color: img.ColorRgb8(255, 255, 255));
  const gap = 0;
  final left = (1200 - size.x * 2 - gap) ~/ 2;
  final top = (1800 - size.y * 2 - gap) ~/ 2;
  for (var r = 0; r < 2; r++) {
    for (var c = 0; c < 2; c++) {
      final dx = left + c * size.x, dy = top + r * size.y;
      img.compositeImage(sheet, p, dstX: dx, dstY: dy);
      img.drawRect(sheet,
          x1: dx, y1: dy, x2: dx + size.x, y2: dy + size.y,
          color: img.ColorRgb8(180, 180, 180));
    }
  }
  return img.encodeJpg(sheet, quality: 95);
}
