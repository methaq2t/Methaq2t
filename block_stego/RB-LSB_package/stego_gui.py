"""
Simple window to hide and recover messages with RB-LSB.
    py -3.14 stego_gui.py
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import stego_tool as T

IMG_TYPES = [("Images", "*.png *.bmp *.tif *.tiff *.jpg *.jpeg"), ("All files", "*.*")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RB-LSB — إخفاء الرسائل واسترجاعها")
        self.geometry("720x600")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.hide_tab(nb)
        self.extract_tab(nb)

    # ---------------------------------------------------------------- hide
    def hide_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  إخفاء رسالة  ")
        self.cover = tk.StringVar()
        ttk.Button(f, text="اختر صورة الغلاف", command=self.pick_cover).pack(anchor="e")
        ttk.Label(f, textvariable=self.cover, foreground="gray").pack(anchor="e", pady=(2, 8))
        ttk.Label(f, text=":نص الرسالة").pack(anchor="e")
        self.msg = tk.Text(f, height=12, wrap="word", font=("Segoe UI", 12))
        self.msg.tag_configure("rtl", justify="right")
        self.msg.pack(fill="both", expand=True)
        self.msg.bind("<KeyRelease>", lambda e: self.msg.tag_add("rtl", "1.0", "end"))
        row = ttk.Frame(f)
        row.pack(fill="x", pady=8)
        self.key1 = ttk.Entry(row, show="*", width=30)
        self.key1.pack(side="right")
        ttk.Label(row, text=":المفتاح  ").pack(side="right")
        opt = ttk.Frame(f)
        opt.pack(fill="x", pady=(0, 8))
        self.robust = tk.BooleanVar(value=False)
        self.strength = tk.StringVar(value="3")
        ttk.Combobox(opt, textvariable=self.strength, values=("1", "2", "3"), width=3, state="readonly").pack(side="right")
        ttk.Label(opt, text=" :القوة").pack(side="right")
        ttk.Checkbutton(opt, text="رسالة قصيرة مقاومة لتغيير الحجم والسطوع والألوان   ",
                        variable=self.robust).pack(side="right")
        opt2 = ttk.Frame(f)
        opt2.pack(fill="x", pady=(0, 8))
        self.compress = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt2, text="ضغط الرسالة تلقائياً قبل الإخفاء (موصى به)   ",
                        variable=self.compress).pack(side="right")
        ttk.Button(f, text="إخفاء وحفظ الصورة (PNG)", command=self.do_hide).pack(anchor="e")
        self.hide_info = tk.StringVar()
        ttk.Label(f, textvariable=self.hide_info, foreground="darkgreen").pack(anchor="e", pady=6)

    def pick_cover(self):
        p = filedialog.askopenfilename(title="صورة الغلاف", filetypes=IMG_TYPES)
        if p:
            self.cover.set(p)

    def do_hide(self):
        msg, key = self.msg.get("1.0", "end-1c"), self.key1.get()
        if not self.cover.get() or not msg or not key:
            messagebox.showwarning("RB-LSB", "اختر الصورة واكتب الرسالة والمفتاح")
            return
        out = filedialog.asksaveasfilename(title="حفظ الصورة الحاملة", defaultextension=".png",
                                           filetypes=[("PNG", "*.png")],
                                           initialfile=os.path.splitext(os.path.basename(self.cover.get()))[0] + "_stego.png")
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
            messagebox.showerror("RB-LSB", str(e))
            return
        if ci["method"] == "plain UTF-8":
            comp = f"الرسالة {ci['original']:,} بايت، دون ضغط"
        else:
            comp = (f"الرسالة {ci['original']:,} ← {ci['packed']:,} بايت بعد الضغط "
                    f"({ci['method']})، أصغر بنسبة {ci['saved_percent']:.0f}%")
        self.hide_info.set(f"تم الحفظ: {os.path.basename(out)}\n{comp}\n"
                           f"أُخفي {n:,} بايت، {detail}، PSNR = {p:.2f} dB، التحقق: {'ناجح' if ok else 'فشل'}")

    # ---------------------------------------------------------------- extract
    def extract_tab(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="  استرجاع رسالة  ")
        self.stego = tk.StringVar()
        ttk.Button(f, text="اختر الصورة الحاملة للرسالة", command=self.pick_stego).pack(anchor="e")
        ttk.Label(f, textvariable=self.stego, foreground="gray").pack(anchor="e", pady=(2, 8))
        row = ttk.Frame(f)
        row.pack(fill="x", pady=4)
        self.key2 = ttk.Entry(row, show="*", width=30)
        self.key2.pack(side="right")
        ttk.Label(row, text=":المفتاح  ").pack(side="right")
        ttk.Button(f, text="استرجاع الرسالة", command=self.do_extract).pack(anchor="e", pady=6)
        self.out = tk.Text(f, height=14, wrap="word", font=("Segoe UI", 12))
        self.out.tag_configure("rtl", justify="right")
        self.out.pack(fill="both", expand=True)
        ttk.Button(f, text="حفظ الرسالة في ملف نصي", command=self.save_msg).pack(anchor="e", pady=6)

    def pick_stego(self):
        p = filedialog.askopenfilename(title="الصورة الحاملة", filetypes=IMG_TYPES)
        if p:
            self.stego.set(p)

    def do_extract(self):
        if not self.stego.get() or not self.key2.get():
            messagebox.showwarning("RB-LSB", "اختر الصورة واكتب المفتاح")
            return
        try:
            msg = T.extract(self.stego.get(), self.key2.get())
        except SystemExit as e:
            messagebox.showerror("RB-LSB", str(e))
            return
        self.out.delete("1.0", "end")
        if msg is None:
            messagebox.showerror("RB-LSB", "لم يُعثر على رسالة: المفتاح خاطئ، أو الصورة لا تحمل رسالة، "
                                           "أو عُدّلت الصورة (ضغط JPEG أو تغيير حجم)")
            return
        self.out.insert("1.0", msg)
        self.out.tag_add("rtl", "1.0", "end")

    def save_msg(self):
        txt = self.out.get("1.0", "end-1c")
        if not txt:
            return
        p = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if p:
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write(txt)


if __name__ == "__main__":
    App().mainloop()
