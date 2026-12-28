"""
One window for the whole project, without the command line:
  1. Hide a message            (RB-LSB, with compression and the robust mode)
  2. Recover a message
  3. Image capacity            (and whether a message fits)
  4. EBH-LSB, paper 3          (AES-256-GCM + Hamming coding; needs the full project and `cryptography`)
  5. Tests and experiments     (runs the scripts and shows their output)

    py -3.14 stego_gui.py        or double-click run_gui.bat
"""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import msg_codec as C  # noqa: E402
import rb_stego as RB  # noqa: E402
import robust_block as RBK  # noqa: E402
import stego_tool as T  # noqa: E402

PAPER3 = os.path.normpath(os.path.join(HERE, "..", "..", "paper3"))
IMG_TYPES = [("Images", "*.png *.bmp *.tif *.tiff *.jpg *.jpeg"), ("All files", "*.*")]
FONT = ("Segoe UI", 12)
MONO = ("Consolas", 10)
APP = "RB-LSB"


def load_ebh():
    """Import ebh_lsb from the paper3 folder of the full project, or explain why it is missing."""
    if not os.path.isfile(os.path.join(PAPER3, "ebh_lsb.py")):
        return None, ("ملفات البحث الثالث غير موجودة بجانب هذه الحزمة.\n"
                      "نزّل المشروع كاملاً من GitHub (github.com/methaq2t/Methaq2t) وشغّل الواجهة من\n"
                      "المجلد block_stego\\RB-LSB_package داخله.")
    if PAPER3 not in sys.path:
        sys.path.insert(0, PAPER3)
    try:
        import ebh_lsb
        return ebh_lsb, None
    except ImportError as e:
        return None, f"ثبّت مكتبة التشفير ثم أعد فتح الواجهة:\npy -3.14 -m pip install cryptography\n\n({e})"


def rtl_text(parent, height):
    t = tk.Text(parent, height=height, wrap="word", font=FONT, undo=True)
    t.tag_configure("rtl", justify="right")
    t.bind("<KeyRelease>", lambda e: t.tag_add("rtl", "1.0", "end"))
    return t


def set_text(widget, text):
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.tag_add("rtl", "1.0", "end")


def key_row(parent, label="المفتاح"):
    row = ttk.Frame(parent)
    row.pack(fill="x", pady=4)
    e = ttk.Entry(row, show="*", width=32)
    e.pack(side="right")
    ttk.Label(row, text=f":{label}  ").pack(side="right")
    return e


def pick_row(parent, button, var, title, save=False):
    row = ttk.Frame(parent)
    row.pack(fill="x", pady=(2, 4))

    def choose():
        p = filedialog.askopenfilename(title=title, filetypes=IMG_TYPES)
        if p:
            var.set(p)
    ttk.Button(row, text=button, command=choose).pack(side="right")
    ttk.Label(row, textvariable=var, foreground="gray").pack(side="right", padx=8)


def ask_png(cover):
    return filedialog.asksaveasfilename(title="حفظ الصورة الحاملة", defaultextension=".png",
                                        filetypes=[("PNG", "*.png")],
                                        initialfile=os.path.splitext(os.path.basename(cover))[0] + "_stego.png")


def describe_ar(ci):
    if ci["method"] == "plain UTF-8":
        return f"الرسالة {ci['original']:,} بايت، دون ضغط"
    return (f"الرسالة {ci['original']:,} ← {ci['packed']:,} بايت بعد الضغط "
            f"({ci['method']})، أصغر بنسبة {ci['saved_percent']:.0f}%")


def open_folder(path):
    os.makedirs(path, exist_ok=True)
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                                   # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError as e:
        messagebox.showerror(APP, f"تعذّر فتح المجلد:\n{path}\n{e}")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RB-LSB — إخفاء الرسائل في الصور")
        self.geometry("780x660")
        self.minsize(700, 560)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.hide_tab(nb)
        self.extract_tab(nb)
        self.capacity_tab(nb)
        self.ebh_tab(nb)
        self.run_tab(nb)

    # ================================================================ 1. hide
    def hide_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  إخفاء رسالة  ")
        self.cover = tk.StringVar()
        pick_row(f, "اختر صورة الغلاف", self.cover, "صورة الغلاف")
        head = ttk.Frame(f)
        head.pack(fill="x")
        ttk.Label(head, text=":نص الرسالة").pack(side="right")
        ttk.Button(head, text="تحميل الرسالة من ملف نصي", command=self.load_msg).pack(side="left")
        self.msg = rtl_text(f, 11)
        self.msg.pack(fill="both", expand=True, pady=(2, 0))
        self.key1 = key_row(f)
        opt = ttk.Frame(f)
        opt.pack(fill="x")
        self.robust = tk.BooleanVar(value=False)
        self.strength = tk.StringVar(value="3")
        ttk.Combobox(opt, textvariable=self.strength, values=("1", "2", "3"), width=3, state="readonly").pack(side="right")
        ttk.Label(opt, text=" :القوة").pack(side="right")
        ttk.Checkbutton(opt, text="رسالة قصيرة مقاومة لتغيير الحجم والسطوع والألوان   ",
                        variable=self.robust).pack(side="right")
        self.compress = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="ضغط الرسالة تلقائياً قبل الإخفاء (موصى به)", variable=self.compress).pack(anchor="e", pady=4)
        ttk.Button(f, text="إخفاء وحفظ الصورة (PNG)", command=self.do_hide).pack(anchor="e")
        self.hide_info = tk.StringVar()
        ttk.Label(f, textvariable=self.hide_info, foreground="darkgreen", justify="right").pack(anchor="e", pady=6)

    def load_msg(self):
        p = filedialog.askopenfilename(title="ملف الرسالة", filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not p:
            return
        try:
            with open(p, encoding="utf-8-sig") as fh:
                set_text(self.msg, fh.read())
        except UnicodeDecodeError:
            messagebox.showerror(APP, "الملف ليس بترميز UTF-8. احفظه من Notepad باختيار Encoding: UTF-8.")

    def do_hide(self):
        msg, key = self.msg.get("1.0", "end-1c"), self.key1.get()
        if not self.cover.get() or not msg or not key:
            messagebox.showwarning(APP, "اختر الصورة واكتب الرسالة والمفتاح")
            return
        out = ask_png(self.cover.get())
        if not out:
            return
        try:
            if self.robust.get():
                out, info, p, ok, n, ci = T.hide_robust(self.cover.get(), msg, out, key, int(self.strength.get()),
                                                        self.compress.get())
                detail = f"وضع مقاوم، القوة {self.strength.get()}"
            else:
                out, info, p, ok, n, ci = T.hide(self.cover.get(), msg, out, key, compress=self.compress.get())
                detail = f"العمق k = {info['k']}"
        except SystemExit as e:
            messagebox.showerror(APP, str(e))
            return
        self.hide_info.set(f"تم الحفظ: {os.path.basename(out)}\n{describe_ar(ci)}\n"
                           f"أُخفي {n:,} بايت، {detail}، PSNR = {p:.2f} dB، التحقق: {'ناجح' if ok else 'فشل'}")

    # ================================================================ 2. extract
    def extract_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  استرجاع رسالة  ")
        self.stego = tk.StringVar()
        pick_row(f, "اختر الصورة الحاملة للرسالة", self.stego, "الصورة الحاملة")
        self.key2 = key_row(f)
        ttk.Button(f, text="استرجاع الرسالة", command=self.do_extract).pack(anchor="e", pady=6)
        self.extract_info = tk.StringVar()
        ttk.Label(f, textvariable=self.extract_info, foreground="darkgreen").pack(anchor="e")
        self.out = rtl_text(f, 14)
        self.out.pack(fill="both", expand=True)
        ttk.Button(f, text="حفظ الرسالة في ملف نصي", command=lambda: self.save_text(self.out)).pack(anchor="e", pady=6)

    def do_extract(self):
        if not self.stego.get() or not self.key2.get():
            messagebox.showwarning(APP, "اختر الصورة واكتب المفتاح")
            return
        try:
            msg, layer = T.extract(self.stego.get(), self.key2.get(), return_layer=True)
        except SystemExit as e:
            messagebox.showerror(APP, str(e))
            return
        self.out.delete("1.0", "end")
        self.extract_info.set("")
        if msg is None:
            messagebox.showerror(APP, "لم يُعثر على رسالة: المفتاح خاطئ، أو الصورة لا تحمل رسالة، "
                                      "أو عُدّلت الصورة (ضغط JPEG أو تغيير حجم)")
            return
        set_text(self.out, msg)
        self.extract_info.set(f"استُرجعت الرسالة ({len(msg):,} حرفاً) من طبقة "
                              f"{'LSB' if layer == 'LSB' else 'الوضع المقاوم'}")

    def save_text(self, widget):
        txt = widget.get("1.0", "end-1c")
        if not txt:
            return
        p = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if p:
            with open(p, "w", encoding="utf-8-sig") as fh:
                fh.write(txt)

    # ================================================================ 3. capacity
    def capacity_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  سعة الصورة  ")
        self.cap_img = tk.StringVar()
        pick_row(f, "اختر صورة", self.cap_img, "الصورة")
        ttk.Button(f, text="احسب السعة", command=self.do_capacity).pack(anchor="e", pady=4)
        self.cap_size = tk.StringVar()
        ttk.Label(f, textvariable=self.cap_size).pack(anchor="e")
        cols = ("chars_c", "chars", "bytes", "k")
        self.cap_table = ttk.Treeview(f, columns=cols, show="headings", height=6)
        for c, w, title in (("k", 120, "العمق"), ("bytes", 140, "السعة (بايت)"),
                            ("chars", 170, "حروف: دون ضغط"), ("chars_c", 280, "حروف: مع الضغط (تقريباً)")):
            self.cap_table.heading(c, text=title)
            self.cap_table.column(c, width=w, anchor="center")
        self.cap_table.pack(fill="x", pady=6)
        ttk.Label(f, text="الأعمدة بعدد الحروف العربية. مع الضغط يأخذ الحرف نحو بايت واحد في الرسائل القصيرة "
                          "و0.5 إلى 0.6 بايت في النصوص الطويلة.",
                  foreground="gray", wraplength=730, justify="right").pack(anchor="e")
        ttk.Separator(f).pack(fill="x", pady=10)
        ttk.Label(f, text="هل تتسع رسالتك؟ (تُؤخذ الرسالة من تبويب «إخفاء رسالة»)").pack(anchor="e")
        ttk.Button(f, text="افحص الرسالة مع هذه الصورة", command=self.do_fit).pack(anchor="e", pady=4)
        self.fit_info = tk.StringVar()
        ttk.Label(f, textvariable=self.fit_info, foreground="darkgreen", justify="right").pack(anchor="e", pady=4)

    def _cap_image(self):
        path = self.cap_img.get() or self.cover.get()
        if not path:
            messagebox.showwarning(APP, "اختر صورة")
            return None
        self.cap_img.set(path)
        try:
            return T.imread(path)
        except SystemExit as e:
            messagebox.showerror(APP, str(e))
            return None

    def do_capacity(self):
        img = self._cap_image()
        if img is None:
            return
        self.cap_size.set(f"الصورة: {img.shape[1]} × {img.shape[0]} بكسل")
        self.cap_table.delete(*self.cap_table.get_children())
        for k in range(1, RB.MAX_K + 1):
            b = RB.capacity_bytes(img, k)
            self.cap_table.insert("", "end", values=(f"{b:,} إلى {int(b / 0.55):,}", f"{b // 2:,}", f"{b:,}", f"k = {k}"))
        grids = RBK._grids_for(img.shape)
        if grids:
            hi = RBK.capacity_bytes(img.shape, max(grids)) // 3
            self.cap_table.insert("", "end", values=(f"حتى نحو {hi:,}", f"{hi // 3 // 2:,} إلى {hi // 2:,}",
                                                     f"{hi // 3:,} إلى {hi:,}", "الوضع المقاوم"))

    def do_fit(self):
        img = self._cap_image()
        msg = self.msg.get("1.0", "end-1c")
        if img is None:
            return
        if not msg:
            messagebox.showwarning(APP, "اكتب الرسالة أولاً في تبويب «إخفاء رسالة»")
            return
        data, ci = C.pack(msg, self.compress.get())
        try:
            k = RB.choose_depth(img, len(data))
            self.fit_info.set(f"{describe_ar(ci)}\nتتسع الرسالة في هذه الصورة بعمق k = {k}"
                              f"{' (أفضل جودة)' if k == 1 else ''}.")
        except RB.MessageTooLarge:
            side = T.min_image_side(len(data))
            self.fit_info.set(f"{describe_ar(ci)}\nلا تتسع الرسالة: أقصى سعة {RB.capacity_bytes(img, RB.MAX_K):,} بايت.\n"
                              f"استعمل صورة لا تقل عن {side} × {side} بكسل.")

    # ================================================================ 4. EBH-LSB (paper 3)
    def ebh_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  EBH-LSB (البحث الثالث)  ")
        self.E, why = load_ebh()
        if self.E is None:
            ttk.Label(f, text=why, foreground="firebrick", justify="right").pack(anchor="e", pady=20)
            return
        ttk.Label(f, text="تشفير AES-256-GCM بكلمة مرور + ترميز هامنغ في الكتل الأعقد. "
                          "كلمة المرور الخاطئة أو الصورة المعدّلة تُرفض ولا تُرجع نصاً تالفاً.",
                  foreground="gray", wraplength=720, justify="right").pack(anchor="e")
        h = ttk.LabelFrame(f, text=" إخفاء ", padding=8)
        h.pack(fill="both", expand=True, pady=(6, 4))
        self.e_cover = tk.StringVar()
        pick_row(h, "اختر صورة الغلاف", self.e_cover, "صورة الغلاف")
        self.e_msg = rtl_text(h, 5)
        self.e_msg.pack(fill="both", expand=True)
        self.e_pw1 = key_row(h, "كلمة المرور")
        ttk.Button(h, text="إخفاء وحفظ الصورة (PNG)", command=self.ebh_hide).pack(anchor="e")
        self.e_hide_info = tk.StringVar()
        ttk.Label(h, textvariable=self.e_hide_info, foreground="darkgreen", justify="right").pack(anchor="e")
        x = ttk.LabelFrame(f, text=" استرجاع ", padding=8)
        x.pack(fill="both", expand=True, pady=4)
        self.e_stego = tk.StringVar()
        pick_row(x, "اختر الصورة الحاملة", self.e_stego, "الصورة الحاملة")
        self.e_pw2 = key_row(x, "كلمة المرور")
        ttk.Button(x, text="استرجاع الرسالة", command=self.ebh_extract).pack(anchor="e")
        self.e_out = rtl_text(x, 4)
        self.e_out.pack(fill="both", expand=True, pady=(4, 0))

    def ebh_hide(self):
        E = self.E
        msg, pw = self.e_msg.get("1.0", "end-1c"), self.e_pw1.get()
        if not self.e_cover.get() or not msg or not pw:
            messagebox.showwarning(APP, "اختر الصورة واكتب الرسالة وكلمة المرور")
            return
        out = ask_png(self.e_cover.get())
        if not out:
            return
        try:
            cover = T.imread(self.e_cover.get())
        except SystemExit as e:
            messagebox.showerror(APP, str(e))
            return
        data, ci = C.pack(msg)
        try:
            stego, info = E.embed(cover, data, pw)
        except E.MessageTooLarge:
            messagebox.showerror(APP, f"الرسالة ({len(data):,} بايت بعد الضغط) أكبر من سعة الصورة "
                                      f"({E.capacity_bytes(cover):,} بايت). استعمل صورة أكبر.")
            return
        out = T.imwrite_png(out, stego)
        ok = E.extract(T.imread(out), pw, as_text=False) == data
        self.e_hide_info.set(f"تم الحفظ: {os.path.basename(out)}\n{describe_ar(ci)}\n"
                             f"رمز هامنغ p = {info['p']}، تغيّر {info['flips']:,} عيّنة، "
                             f"PSNR = {T.psnr(cover, stego):.2f} dB، التحقق: {'ناجح' if ok else 'فشل'}")

    def ebh_extract(self):
        E = self.E
        if not self.e_stego.get() or not self.e_pw2.get():
            messagebox.showwarning(APP, "اختر الصورة واكتب كلمة المرور")
            return
        try:
            img = T.imread(self.e_stego.get())
            msg = C.unpack(E.extract(img, self.e_pw2.get(), as_text=False))
        except SystemExit as e:
            messagebox.showerror(APP, str(e))
            return
        except Exception:
            self.e_out.delete("1.0", "end")
            messagebox.showerror(APP, "لم يُعثر على رسالة: كلمة المرور خاطئة، أو الصورة لا تحمل رسالة EBH-LSB، "
                                      "أو عُدّلت الصورة. التحقق بالوسم (GCM) رفضها.")
            return
        set_text(self.e_out, msg)

    # ================================================================ 5. tests and experiments
    def run_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  التجارب والنتائج  ")
        tasks = [
            ("اختبار البرنامج (3 اختبارات)", [("test_rb_stego.py", HERE), ("test_robust.py", HERE), ("test_compress.py", HERE)]),
            ("تشغيل تجارب البحث الثاني", [("run_experiments.py", HERE)]),
            ("مطابقة النتائج مع البحث", [("check_results.py", HERE)]),
            ("تقييم الوضع المقاوم", [("robust_eval.py", HERE)]),
            ("عرض جداول النتائج", [("show_results.py", HERE)]),
        ]
        if os.path.isfile(os.path.join(PAPER3, "experiments3.py")):
            tasks.append(("تشغيل تجارب البحث الثالث", [("experiments3.py", PAPER3)]))
        grid = ttk.Frame(f)
        grid.pack(fill="x")
        self.run_buttons = []
        for i, (label, steps) in enumerate(tasks):
            b = ttk.Button(grid, text=label, command=lambda s=steps, n=label: self.start(n, s))
            b.grid(row=i // 2, column=1 - i % 2, sticky="ew", padx=4, pady=3)
            self.run_buttons.append(b)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=6)
        self.stop_btn = ttk.Button(bar, text="إيقاف", command=self.stop, state="disabled")
        self.stop_btn.pack(side="right")
        ttk.Button(bar, text="فتح مجلد نتائج البحث الثاني",
                   command=lambda: open_folder(os.path.join(HERE, "results"))).pack(side="left", padx=2)
        if os.path.isdir(PAPER3):
            ttk.Button(bar, text="فتح مجلد نتائج البحث الثالث",
                       command=lambda: open_folder(os.path.join(PAPER3, "results"))).pack(side="left", padx=2)
        self.run_status = tk.StringVar(value="اختر مهمة. يظهر ناتجها هنا أثناء التشغيل.")
        self.status_label = ttk.Label(f, textvariable=self.run_status)
        self.status_label.pack(anchor="e")
        self.log = tk.Text(f, height=16, wrap="none", font=MONO)
        ys = ttk.Scrollbar(f, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("good", foreground="darkgreen")
        self.log.tag_configure("bad", foreground="firebrick")
        self.proc = None
        self.lines = queue.Queue()

    def start(self, name, steps):
        if self.proc is not None:
            return
        for b in self.run_buttons:
            b.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.log.delete("1.0", "end")
        self.run_status.set(f"يجري: {name} ...")
        self.status_label.configure(foreground="black")
        threading.Thread(target=self._worker, args=(name, steps), daemon=True).start()
        self.after(100, self._poll)

    def _worker(self, name, steps):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        code = 0
        for script, cwd in steps:
            self.lines.put(("head", f"> {script}\n"))
            try:
                self.proc = subprocess.Popen([sys.executable, "-u", script], cwd=cwd, env=env,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                             encoding="utf-8", errors="replace", creationflags=flags)
            except OSError as e:
                self.lines.put(("bad", f"{e}\n"))
                code = 1
                break
            for line in self.proc.stdout:
                self.lines.put(("line", line))
            code = self.proc.wait()
            if code != 0:
                break
        self.proc = None
        self.lines.put(("done", (name, code)))

    def _poll(self):
        while True:
            try:
                kind, val = self.lines.get_nowait()
            except queue.Empty:
                break
            if kind == "done":
                name, code = val
                for b in self.run_buttons:
                    b.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                if code == 0:
                    self.run_status.set(f"انتهى بنجاح: {name}")
                    self.status_label.configure(foreground="darkgreen")
                else:
                    self.run_status.set(f"توقّف أو فشل: {name} (رمز الخروج {code}). راجع الناتج أدناه.")
                    self.status_label.configure(foreground="firebrick")
                return
            tag = ()
            if kind == "head":
                tag = ("good",)
            elif kind == "bad" or "Error" in val or "FAILED" in val or "DIFFERENT" in val:
                tag = ("bad",)
            elif val.strip() in ("OK",) or "MATCH" in val:
                tag = ("good",)
            self.log.insert("end", val, tag)
            self.log.see("end")
        self.after(100, self._poll)

    def stop(self):
        p = self.proc
        if p is not None:
            p.terminate()


if __name__ == "__main__":
    App().mainloop()
