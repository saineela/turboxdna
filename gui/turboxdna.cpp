// TurboXDNA: a small chat window for Llama 3.2 1B on the NPU. It starts `scripts\py.cmd -u -m ngpu.serve` and talks to it
// over pipes (the protocol is described in ngpu/serve.py). Plain Win32; build with gui\build.cmd.
#ifndef UNICODE
#define UNICODE
#define _UNICODE
#endif
#define NOMINMAX
#include <windows.h>
#include <objidl.h>
#include <gdiplus.h>
#include <dwmapi.h>
#include <commctrl.h>
#include <richedit.h>
#include <uxtheme.h>
#include <string>
#include <thread>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "gdiplus.lib")
#pragma comment(lib, "dwmapi.lib")
#pragma comment(lib, "uxtheme.lib")
// common controls 6, for the hint in the empty input box
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

static const COLORREF BG = RGB(10, 12, 24), PANEL = RGB(21, 24, 46), TEXT = RGB(232, 234, 248), MUTED = RGB(140, 146, 188),
                      AMBER = RGB(255, 176, 84), INK = RGB(30, 18, 8);
enum { ID_SEND = 1, ID_NEW, ID_INPUT, ID_LOG };
static const UINT WM_LINE = WM_APP, WM_GONE = WM_APP + 1;

static HWND g_win, g_log, g_input, g_send, g_new;
static HANDLE g_to_child, g_proc;
static HFONT g_font, g_title, g_small, g_bold;
static HBRUSH g_bg, g_panel;
static Gdiplus::Image *g_icon;
static std::wstring g_status = L"Loading the model on the NPU...", g_root, g_noise;
static bool g_ready, g_busy, g_dead, g_error_shown;
static int g_reply_at = -1;  // where the answer being written starts in the transcript
static int g_dpi = 96;

static int S(int v) { return MulDiv(v, g_dpi, 96); }

static std::wstring widen(const std::string &s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

static std::string narrow(const std::wstring &w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static void to_child(const std::string &line) {
    if (!g_to_child) return;
    std::string s = line + "\n";
    DWORD done;
    WriteFile(g_to_child, s.data(), (DWORD)s.size(), &done, nullptr);
}

// ---- the transcript -------------------------------------------------------------------------------------------------

// replaces the text from `from` to the end (from < 0: appends) and returns where the new text starts
static int put(const std::wstring &text, COLORREF colour, bool bold, int from = -1) {
    CHARRANGE r;
    if (from < 0) {
        GETTEXTLENGTHEX len = {GTL_NUMCHARS | GTL_PRECISE, 1200};
        from = (int)SendMessage(g_log, EM_GETTEXTLENGTHEX, (WPARAM)&len, 0);
        r = {from, from};
    } else {
        r = {from, -1};
    }
    SendMessage(g_log, EM_EXSETSEL, 0, (LPARAM)&r);
    CHARFORMAT2 f = {};
    f.cbSize = sizeof f;
    f.dwMask = CFM_COLOR | CFM_BOLD;
    f.dwEffects = bold ? CFE_BOLD : 0;
    f.crTextColor = colour;
    SendMessage(g_log, EM_SETCHARFORMAT, SCF_SELECTION, (LPARAM)&f);
    SendMessage(g_log, EM_REPLACESEL, FALSE, (LPARAM)text.c_str());
    SendMessage(g_log, WM_VSCROLL, SB_BOTTOM, 0);
    return from;
}

static void refresh() {
    SetWindowText(g_send, g_busy ? L"Stop" : L"Send");
    EnableWindow(g_send, g_ready && !g_dead);
    EnableWindow(g_new, g_ready && !g_busy && !g_dead);
    InvalidateRect(g_win, nullptr, TRUE);
    InvalidateRect(g_send, nullptr, TRUE);
    InvalidateRect(g_new, nullptr, TRUE);
}

static void send_clicked() {
    if (!g_ready || g_dead) return;
    if (g_busy) {
        to_child("stop");
        return;
    }
    int n = GetWindowTextLength(g_input);
    std::wstring w(n + 1, 0);
    GetWindowText(g_input, &w[0], n + 1);
    w.resize(n);
    if (w.find_first_not_of(L" \t\r\n") == std::wstring::npos) return;
    std::string escaped;
    for (char c : narrow(w)) {
        if (c == '\\') escaped += "\\\\";
        else if (c == '\n') escaped += "\\n";
        else if (c != '\r') escaped += c;
    }
    SetWindowText(g_input, L"");
    put(L"You\n", AMBER, true);
    put(w + L"\n\n", TEXT, false);
    put(L"Llama\n", RGB(178, 130, 236), true);
    g_reply_at = put(L"...", MUTED, false);
    g_busy = true;
    g_status = L"Writing...";
    to_child("say " + escaped);
    refresh();
}

static std::wstring unescape(const std::string &s) {
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size()) out += s[++i] == 'n' ? '\n' : s[i];
        else out += s[i];
    }
    return widen(out);
}

static void on_line(const std::string &line) {
    if (line.compare(0, 4, "@TX ") != 0) {
        if (!line.empty()) g_noise = widen(line);  // kept to show why the engine ended
        return;
    }
    size_t sp = line.find(' ', 4);
    std::string kind = line.substr(4, sp == std::string::npos ? std::string::npos : sp - 4);
    std::wstring text = sp == std::string::npos ? L"" : unescape(line.substr(sp + 1));
    if (kind == "ready") {
        g_ready = true;
        g_status = L"Ready: Llama 3.2 1B on the NPU";
        put(L"Type a message and press Enter.\n\n", MUTED, false);
        SetFocus(g_input);
        refresh();
    } else if (kind == "part" && g_reply_at >= 0) {
        put(text, TEXT, false, g_reply_at);
    } else if (kind == "done") {
        put(L"\n", TEXT, false);
        put(text + L"\n\n", MUTED, false);
        g_reply_at = -1;
        g_busy = false;
        g_status = L"Ready: " + text.substr(0, text.find(L" \x00B7"));
        refresh();
        SetFocus(g_input);
    } else if (kind == "error") {
        put(L"\n" + text + L"\n\n", RGB(255, 112, 112), false);
        g_error_shown = true;
        g_reply_at = -1;
        g_busy = false;
        g_status = L"Something went wrong";
        refresh();
    }
}

// ---- the engine process ---------------------------------------------------------------------------------------------

static bool start_engine() {
    SECURITY_ATTRIBUTES sa = {sizeof sa, nullptr, TRUE};
    HANDLE in_r, in_w, out_r, out_w;
    if (!CreatePipe(&in_r, &in_w, &sa, 1 << 16) || !CreatePipe(&out_r, &out_w, &sa, 1 << 16)) return false;
    SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFO si = {sizeof si};
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_r;
    si.hStdOutput = si.hStdError = out_w;
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = L"cmd.exe /s /c \"\"" + g_root + L"\\scripts\\py.cmd\" -u -m ngpu.serve\"";
    BOOL ok = CreateProcess(nullptr, &cmd[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, g_root.c_str(), &si, &pi);
    CloseHandle(in_r);
    CloseHandle(out_w);
    if (!ok) return false;
    CloseHandle(pi.hThread);
    g_proc = pi.hProcess;
    g_to_child = in_w;
    std::thread([out_r] {
        std::string buf;
        char chunk[4096];
        DWORD n;
        while (ReadFile(out_r, chunk, sizeof chunk, &n, nullptr) && n) {
            buf.append(chunk, n);
            size_t end;
            while ((end = buf.find('\n')) != std::string::npos) {
                std::string *line = new std::string(buf.substr(0, end));
                buf.erase(0, end + 1);
                if (!line->empty() && line->back() == '\r') line->pop_back();
                if (!PostMessage(g_win, WM_LINE, 0, (LPARAM)line)) delete line;
            }
        }
        PostMessage(g_win, WM_GONE, 0, 0);
        CloseHandle(out_r);
    }).detach();
    return true;
}

// ---- the window -----------------------------------------------------------------------------------------------------

static void layout() {
    RECT r;
    GetClientRect(g_win, &r);
    int w = r.right, h = r.bottom, m = S(18), bar = S(40), top = S(92), bottom = h - m - bar;
    MoveWindow(g_log, m, top, w - 2 * m, bottom - top - S(14), TRUE);
    MoveWindow(g_input, m + S(12), bottom + S(9), w - 2 * m - S(228), bar - S(14), TRUE);
    MoveWindow(g_send, w - m - S(196), bottom, S(92), bar, TRUE);
    MoveWindow(g_new, w - m - S(96), bottom, S(96), bar, TRUE);
}

static void paint(HDC dc) {
    RECT r;
    GetClientRect(g_win, &r);
    FillRect(dc, &r, g_bg);
    if (g_icon) {
        Gdiplus::Graphics g(dc);
        g.SetInterpolationMode(Gdiplus::InterpolationModeHighQualityBicubic);
        g.DrawImage(g_icon, S(18), S(20), S(52), S(52));
    }
    SetBkMode(dc, TRANSPARENT);
    SelectObject(dc, g_title);
    SetTextColor(dc, TEXT);
    TextOut(dc, S(82), S(16), L"Turbo", 5);
    SIZE sz;
    GetTextExtentPoint32(dc, L"Turbo", 5, &sz);
    SetTextColor(dc, AMBER);
    TextOut(dc, S(82) + sz.cx, S(16), L"XDNA", 4);
    SelectObject(dc, g_small);
    SetTextColor(dc, MUTED);
    TextOut(dc, S(84), S(55), g_status.c_str(), (int)g_status.size());
    int m = S(18), bar = S(40);
    RECT box = {m, r.bottom - m - bar, r.right - m - S(208), r.bottom - m};
    FillRect(dc, &box, g_panel);
}

static void draw_button(const DRAWITEMSTRUCT *d) {
    bool primary = d->CtlID == ID_SEND, off = d->itemState & ODS_DISABLED, down = d->itemState & ODS_SELECTED;
    HBRUSH b = CreateSolidBrush(off ? PANEL : primary ? (down ? RGB(226, 150, 66) : AMBER) : (down ? BG : RGB(38, 43, 74)));
    FillRect(d->hDC, &d->rcItem, b);
    DeleteObject(b);
    wchar_t text[16];
    GetWindowText(d->hwndItem, text, 16);
    SetBkMode(d->hDC, TRANSPARENT);
    SetTextColor(d->hDC, off ? MUTED : primary ? INK : TEXT);
    SelectObject(d->hDC, g_bold);
    RECT r = d->rcItem;
    DrawText(d->hDC, text, -1, &r, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

static HFONT font(int px, int weight, const wchar_t *face = L"Segoe UI") {
    return CreateFont(-S(px), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, face);
}

static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_SIZE: layout(); InvalidateRect(h, nullptr, TRUE); return 0;
    case WM_GETMINMAXINFO: ((MINMAXINFO *)lp)->ptMinTrackSize = {S(520), S(440)}; return 0;
    case WM_ERASEBKGND: return 1;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        paint(dc);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_DRAWITEM: draw_button((DRAWITEMSTRUCT *)lp); return TRUE;
    case WM_CTLCOLOREDIT: SetTextColor((HDC)wp, TEXT); SetBkColor((HDC)wp, PANEL); return (LRESULT)g_panel;
    case WM_COMMAND:
        if (LOWORD(wp) == ID_SEND) send_clicked();
        if (LOWORD(wp) == ID_NEW && g_ready && !g_busy) {
            to_child("reset");
            SetWindowText(g_log, L"");
            put(L"New chat.\n\n", MUTED, false);
            SetFocus(g_input);
        }
        return 0;
    case WM_LINE: {
        std::string *line = (std::string *)lp;
        on_line(*line);
        delete line;
        return 0;
    }
    case WM_GONE:
        g_dead = true;
        g_busy = false;
        if (!g_error_shown) put(L"\nThe engine stopped. " + g_noise + L"\n", RGB(255, 112, 112), false);
        g_status = L"The engine is not running. Close the window and open it again.";
        refresh();
        return 0;
    case WM_DESTROY:
        to_child("exit");  // the engine ends by itself; it is never killed in the middle of an NPU run
        if (g_to_child) CloseHandle(g_to_child);
        g_to_child = nullptr;
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProc(h, msg, wp, lp);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_SYSTEM_AWARE);
    g_dpi = GetDpiForSystem();
    wchar_t path[MAX_PATH];
    GetModuleFileName(nullptr, path, MAX_PATH);
    g_root = path;
    g_root.erase(g_root.find_last_of(L'\\'));  // ...\gui
    g_root.erase(g_root.find_last_of(L'\\'));  // the project
    Gdiplus::GdiplusStartupInput gsi;
    ULONG_PTR gdip;
    Gdiplus::GdiplusStartup(&gdip, &gsi, nullptr);
    g_icon = Gdiplus::Image::FromFile((g_root + L"\\assets\\turboxdna-small.png").c_str());
    LoadLibrary(L"Msftedit.dll");
    g_bg = CreateSolidBrush(BG);
    g_panel = CreateSolidBrush(PANEL);
    g_font = font(16, FW_NORMAL);
    g_bold = font(15, FW_SEMIBOLD);
    g_title = font(32, FW_BOLD);
    g_small = font(13, FW_NORMAL);

    WNDCLASS wc = {};
    wc.lpfnWndProc = proc;
    wc.hInstance = inst;
    wc.hIcon = (HICON)LoadImage(nullptr, (g_root + L"\\assets\\turboxdna.ico").c_str(), IMAGE_ICON, 0, 0,
                                LR_LOADFROMFILE | LR_DEFAULTSIZE);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"TurboXDNA";
    RegisterClass(&wc);
    g_win = CreateWindow(L"TurboXDNA", L"TurboXDNA", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT,
                         S(780), S(680), nullptr, nullptr, inst, nullptr);
    BOOL dark = TRUE;
    DwmSetWindowAttribute(g_win, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof dark);
    g_log = CreateWindow(L"RICHEDIT50W", L"", WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL,
                         0, 0, 0, 0, g_win, (HMENU)ID_LOG, inst, nullptr);
    g_input = CreateWindow(L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL, 0, 0, 0, 0, g_win,
                           (HMENU)ID_INPUT, inst, nullptr);
    g_send = CreateWindow(L"BUTTON", L"Send", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_TABSTOP, 0, 0, 0, 0, g_win,
                          (HMENU)ID_SEND, inst, nullptr);
    g_new = CreateWindow(L"BUTTON", L"New chat", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_TABSTOP, 0, 0, 0, 0, g_win,
                         (HMENU)ID_NEW, inst, nullptr);
    for (HWND c : {g_log, g_input}) SendMessage(c, WM_SETFONT, (WPARAM)g_font, TRUE);
    SendMessage(g_log, EM_SETBKGNDCOLOR, 0, BG);
    SetWindowTheme(g_log, L"DarkMode_Explorer", nullptr);  // the dark scroll bar
    SendMessage(g_log, EM_EXLIMITTEXT, 0, 4 << 20);
    SendMessage(g_input, EM_SETCUEBANNER, TRUE, (LPARAM)L"Ask Llama something");
    layout();
    ShowWindow(g_win, show);
    refresh();
    if (!start_engine()) {
        put(L"Could not start scripts\\py.cmd. Is gui\\turboxdna.exe still inside the project folder?\n", RGB(255, 112, 112), false);
        g_dead = true;
        refresh();
    }
    MSG m;
    while (GetMessage(&m, nullptr, 0, 0) > 0) {
        if (m.message == WM_KEYDOWN && m.wParam == VK_RETURN && m.hwnd == g_input) {
            if (!g_busy) send_clicked();
            continue;
        }
        TranslateMessage(&m);
        DispatchMessage(&m);
    }
    delete g_icon;
    Gdiplus::GdiplusShutdown(gdip);
    return 0;
}
