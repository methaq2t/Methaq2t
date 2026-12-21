# حزمة RB-LSB — بحث "Hiding Message in an Image Using Block-Based Method"

هذه الحزمة مستقلة تماماً: لا تحتاج ملفات البحث الأول ولا الإنترنت.
كل أرقام البحث تخرج من `run_experiments.py`، والنتيجة مطابقة لما في البحث حرفياً.

## المحتويات
| الملف | الوظيفة |
|---|---|
| `rb_stego.py` | الطريقة المقترحة (الإخفاء والاستخراج). **لا تعدّله.** |
| `steganalysis.py` | محلّلات الكشف RS وSPA وWS ومقياس AUC |
| `run_experiments.py` | كل تجارب البحث على صور USC-SIPI (النتائج في `results/` والأشكال في `figures/`) |
| `test_rb_stego.py` | 7 اختبارات للتأكد من صحة الطريقة |
| `check_results.py` | يقارن نتائجك بنتائج البحث في `reference_results/` |
| `data/images_sipi/` | صور USC-SIPI السبع المستخدمة في البحث (لا تغيّرها) |
| `data/images/` | مجموعة الصور السابقة (ثماني صور + IHC)، اختيارية للمقارنة فقط |
| `data/corpus_ar.txt` | النص العربي المستخدم كرسالة |

## التشغيل على Windows
افتح Command Prompt داخل مجلد الحزمة ثم نفّذ بالترتيب (استخدم نسخة Python نفسها في كل الأوامر، مثلاً 3.14):

```
py -3.14 -m pip install -r requirements.txt
py -3.14 test_rb_stego.py
py -3.14 run_experiments.py
py -3.14 check_results.py
```

- المكتبات المطلوبة ثلاث فقط: numpy وopencv-python وmatplotlib (الأخيرة للأشكال فقط؛ إن لم تُثبَّت تُنتج كل الأرقام وتُتخطّى الأشكال).
- لمعرفة نسخ Python المثبتة لديك: `py --list`.
- يجب أن تظهر في الاختبارات كلمة `OK`.
- `run_experiments.py` يطبع `dataset sipi | images 7 crops 76` ثم مراحل التجارب، ويستغرق من دقيقة إلى 5 دقائق حسب الجهاز.
- `check_results.py` يجب أن ينتهي بعبارة `ALL RESULTS MATCH THE PAPER`.

## قاعدة صور USC-SIPI (صور البحث)
البحث يستخدم سبع صور من قاعدة USC-SIPI، وهي في `data/images_sipi/`:
Mandrill (Baboon) وPeppers وSplash وSailboat بحجم 512×512، وHouse وTree وJelly beans بحجم 256×256.
الأوامر أعلاه تعمل عليها افتراضياً، والنتائج في `results/` والأشكال في `figures/`.

المجموعة السابقة (ثماني صور في `data/images/`) ما زالت موجودة للمقارنة فقط، وتُشغَّل بإضافة `--dataset extra`:
```
py -3.14 run_experiments.py --dataset extra
py -3.14 show_results.py --dataset extra
py -3.14 check_results.py --dataset extra
```
نتائجها تُحفظ في `results_extra/` و`figures_extra/` ولا تختلط بنتائج البحث.

## قراءة النتائج
بعد انتهاء `run_experiments.py` نفّذ:

```
py -3.14 show_results.py
```

يطبع جداول البحث نفسها (الجداول 2 إلى 6 والشكل 6 وقسم 5.7)، ويحفظها في:
- `results/summary.txt` — كل الجداول نصاً (افتحه بـ Notepad).
- `results/table*.csv` — كل جدول في ملف (افتحه بـ Excel).
- الأشكال في مجلد `figures/` (صور PNG).

## إخفاء رسالة واسترجاعها (للاستخدام الفعلي)
**بالواجهة الرسومية (الأسهل):**
```
py -3.14 stego_gui.py
```
- تبويب «إخفاء رسالة»: اختر الصورة، اكتب الرسالة والمفتاح، ثم «إخفاء وحفظ الصورة».
- تبويب «استرجاع رسالة»: اختر الصورة الحاملة، اكتب المفتاح نفسه، ثم «استرجاع الرسالة».

**من سطر الأوامر:**
```
py -3.14 stego_tool.py hide cover.png message.txt stego.png --key MYKEY
py -3.14 stego_tool.py extract stego.png --key MYKEY
py -3.14 stego_tool.py capacity cover.png
```
- `message.txt` ملف نصي بترميز UTF-8 (في Notepad: Save As ثم Encoding: UTF-8).
- الاسترجاع يحفظ الرسالة في `stego_message.txt`؛ افتحه بـ Notepad (نافذة الأوامر لا تعرض العربية جيداً).

## الوضع المقاوم: رسالة قصيرة تنجو من تغيير الحجم والسطوع والألوان
طريقة البت الأقل أهمية (LSB) لا يمكن أن تنجو من تغيير الحجم أو السطوع، لأن هذه العمليات تعيد حساب كل بكسل.
لذلك أضفنا طبقة ثانية في المجال المكاني دون أي تحويل (`robust_block.py`):
- شبكة كتل **نسبية** (حدودها نسب من الطول والعرض)، فتبقى كل كتلة في مكانها بعد التكبير أو التصغير.
- كل بت يُنشر على عشرات الكتل المتفرقة بإشارات من المفتاح، ويُقرأ من **إشارة** مجموع فروق متوسطات الكتل عن جيرانها؛ فتغيّر السطوع يُلغى في الفرق، وتغيّر التباين لا يقلب الإشارة.
- التغيير أكبر في الكتل كثيرة التفاصيل وأصغر في الملساء (إخفاء إدراكي)، ويتحقق المُخفي من النتيجة قبل الحفظ.

```
py -3.14 stego_tool.py hide cover.png --text "رسالة قصيرة" stego.png --key MYKEY --robust
py -3.14 stego_tool.py extract stego.png --key MYKEY
```
- `--strength 3` (الافتراضي): ينجو حتى من تصغير الصورة إلى النصف، بجودة أقل (PSNR نحو 33 dB).
- `--strength 2`: جودة أعلى (نحو 36 dB) وينجو من كل التعديلات ما عدا التصغير الشديد إلى النصف.
- الاسترجاع يجرّب الطبقتين تلقائياً ويخبرك أيّهما وجد الرسالة.
- الثمن: السعة صغيرة (عشرات البايتات في صورة 512×512، أكثر في الصور الكبيرة)، والجودة أقل من LSB.
- لتقييم المتانة: `py -3.14 robust_eval.py` ثم `py -3.14 show_results.py`.

## مثال استخدام مباشر
```python
import cv2, rb_stego as RB
cover = cv2.imread("data/images_sipi/peppers.png")
stego, info = RB.embed(cover, "رسالة سرية", "my-key")
cv2.imwrite("stego.png", stego)            # احفظ بصيغة PNG فقط (JPEG يتلف الرسالة)
print(RB.extract(cv2.imread("stego.png"), "my-key"))
```

## ملاحظات
- لا تسمِّ أي ملف `experiments.py` داخل هذا المجلد، ولا تعدّل `rb_stego.py`؛ أي تعديل يغيّر النتائج ويُفشل الاستخراج.
- احفظ الصورة الحاملة بصيغة PNG أو BMP؛ أي ضغط بفقد (JPEG) أو تغيير حجم يدمّر الرسالة، وتكتشف الطريقة ذلك عبر CRC-32.
