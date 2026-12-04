# -*- coding: utf-8 -*-
"""用 WPS 把 docx 转成 PDF，并回报页数。"""
import os
import time

import pythoncom
import win32com.client

import common as C

DOCX = os.path.join(C.ROOT, "2025150283_陈彬_自然语言处理大作业.docx")
PDF = os.path.join(C.ROOT, "2025150283_陈彬_自然语言处理大作业.pdf")


def main():
    pythoncom.CoInitialize()
    app = None
    for name in ["KWPS.Application", "Word.Application"]:
        try:
            app = win32com.client.Dispatch(name)
            print("using", name)
            break
        except Exception as e:
            print(name, "fail", e)
    doc = app.Documents.Open(DOCX)
    pages = doc.ComputeStatistics(2)  # wdStatisticPages
    doc.SaveAs(PDF, FileFormat=17)
    print("pages", pages)
    doc.Close(0)
    try:
        app.Quit()
    except Exception as e:
        print("quit ignore", e)
    time.sleep(1)
    print("saved", PDF, os.path.getsize(PDF))


if __name__ == "__main__":
    main()
