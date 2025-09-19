import tkinter as tk
from tkinter import filedialog
import sys

def pick_folder(title="請選擇資料夾"):
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory(title=title)
    root.destroy()
    print(folder_path)
    return folder_path

if __name__ == "__main__":
    title = sys.argv[1] if len(sys.argv) > 1 else "請選擇資料夾"
    pick_folder(title)
