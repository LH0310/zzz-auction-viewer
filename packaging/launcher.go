// Build on a clean release host with GOOS=windows GOARCH=amd64 and -trimpath.
package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	_ "embed"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

var displayVersion string // injected from the archived viewer_version.py

//go:embed runtime.zip
var runtimeData []byte

//go:embed viewer.zip
var viewerData []byte

func unpack(root string, data []byte) error {
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return err
	}
	for _, f := range z.File {
		if f.FileInfo().IsDir() {
			continue
		}
		name := filepath.FromSlash(f.Name)
		if !filepath.IsLocal(name) || !f.Mode().IsRegular() {
			return fmt.Errorf("invalid package member %q", name)
		}
		dst := filepath.Join(root, name)
		if err = os.MkdirAll(filepath.Dir(dst), 0700); err != nil {
			return err
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			in.Close()
			return err
		}
		_, copyErr := io.Copy(out, in)
		in.Close()
		closeErr := out.Close()
		if copyErr != nil {
			return copyErr
		}
		if closeErr != nil {
			return closeErr
		}
	}
	return nil
}

func run(root string, args ...string) error {
	cmd := exec.Command(filepath.Join(root, "runtime", "python.exe"), append([]string{"-I", "-B", "-X", "utf8"}, args...)...)
	cmd.Dir = root
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

// Windows can briefly deny a directory rename while a file used by
// the self-test is still open. Keep the verified staging tree intact.
func installVerified(temp, dest string) error {
	deadline := time.Now().Add(15 * time.Second)
	for delay := 100 * time.Millisecond; ; delay = min(delay*2, time.Second) {
		err := os.Rename(temp, dest)
		if err == nil {
			return nil
		}
		if !(errors.Is(err, syscall.ERROR_ACCESS_DENIED) ||
			errors.Is(err, syscall.Errno(32)) || errors.Is(err, syscall.Errno(33))) {
			return err
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return err
		}
		fmt.Println("安装目录暂时被占用，正在自动重试…")
		time.Sleep(min(delay, remaining))
	}
}

// All user paths travel as arguments or UTF-8 output, never as script source.
func pickFolder() (string, error) {
	const script = `
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$d = New-Object System.Windows.Forms.FolderBrowserDialog
$d.Description = '选择安装位置。将在这里创建 AuctionViewerReleases，存放程序、设置和对局记录。取消将退出。'
if ($d.ShowDialog() -eq 'OK') { [Console]::Write($d.SelectedPath) }
$d.Dispose()`
	shell := filepath.Join(os.Getenv("SystemRoot"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
	out, err := exec.Command(shell, "-NoProfile", "-STA", "-Command", script).Output()
	if err != nil {
		return "", fmt.Errorf("无法打开文件夹选择器，可用 --install-dir 指定绝对路径：%w", err)
	}
	return string(out), nil
}

func dataDirectory(parent, local string) string {
	if parent == "" || strings.EqualFold(filepath.Clean(parent), filepath.Join(local, "AuctionViewerReleases")) {
		return local
	}
	return filepath.Join(parent, "data")
}

func mainTask() error {
	installOnly := flag.Bool("install-only", false, "完成安装和资料迁移后退出")
	check := flag.Bool("check", false, "仅自检")
	choose := flag.Bool("choose", false, "重新选择安装位置")
	dir := flag.String("install-dir", "", "安装位置的绝对路径")
	flag.Parse()
	if (*installOnly && (*check || flag.NArg() != 0)) || (*choose && *dir != "") || flag.NArg() > 1 || (flag.NArg() == 1 && (*check || !strings.EqualFold(filepath.Ext(flag.Arg(0)), ".json"))) {
		return errors.New("请指定一个安装位置和至多一个诊断 JSON 文件")
	}
	for _, k := range []string{"AUCTION_PEER", "AUCTION_SAVE_IMAGES", "AUCTION_PERF_LOG"} {
		os.Setenv(k, "0")
	}
	local, err := os.UserCacheDir()
	if err != nil {
		return err
	}
	pref := filepath.Join(local, "AuctionViewer-install.txt")
	data, e := os.ReadFile(pref)
	if e != nil && !os.IsNotExist(e) {
		return e
	}
	previous := strings.TrimSpace(string(data))
	if previous != "" && !filepath.IsAbs(previous) {
		return errors.New("保存的安装位置无效")
	}
	base := *dir
	if base == "" && !*choose {
		base = previous
		if base == "" && *check {
			base = local
		}
	}
	remember := *choose || *dir != "" || base == ""
	if base == "" {
		base, err = pickFolder()
		if err != nil || base == "" {
			return err
		}
	}
	if !filepath.IsAbs(base) {
		return errors.New("请选择完整的安装路径")
	}
	parent := filepath.Clean(base)
	if !strings.EqualFold(filepath.Base(parent), "AuctionViewerReleases") {
		parent = filepath.Join(parent, "AuctionViewerReleases")
	}
	fmt.Println("安装目录", parent)
	dataRoot := dataDirectory(parent, local)
	if err = os.Setenv("AUCTION_DATA_ROOT", dataRoot); err != nil {
		return err
	}
	if err = os.MkdirAll(parent, 0700); err != nil {
		return err
	}
	hash := sha256.New()
	hash.Write(runtimeData)
	hash.Write(viewerData)
	dest := filepath.Join(parent, fmt.Sprintf("%s-%x", displayVersion, hash.Sum(nil)[:8]))
	if _, err = os.Stat(filepath.Join(dest, "ready")); os.IsNotExist(err) {
		temp, err := os.MkdirTemp(parent, "setup-")
		if err != nil {
			return err
		}
		defer os.RemoveAll(temp)
		fmt.Println("1/3  正在解压离线运行环境，请稍候…")
		if err = unpack(temp, runtimeData); err != nil {
			return err
		}
		if err = unpack(temp, viewerData); err != nil {
			return err
		}
		fmt.Println("2/3  正在准备本地模型…")
		if err = run(temp, "setup_assets.py"); err != nil {
			return err
		}
		fmt.Println("3/3  正在检查识别、估值和悬浮窗…")
		if err = run(temp, "check.py"); err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(temp, "ready"), []byte(displayVersion), 0600); err != nil {
			return err
		}
		if err = installVerified(temp, dest); err != nil {
			return err
		}
	} else if err != nil {
		return err
	}
	verify := []string{"check.py", "--assets"}
	if !*check && flag.NArg() == 0 {
		oldRoot := dataDirectory(previous, local)
		if !strings.EqualFold(oldRoot, dataRoot) {
			verify = []string{"check.py", "--migrate", oldRoot}
		} else if !strings.EqualFold(local, dataRoot) {
			// Builds 178 and 179 remembered custom locations without importing the old default.
			verify = []string{"check.py", "--upgrade-default", local}
		}
	}
	if err = run(dest, verify...); err != nil {
		if len(verify) == 3 {
			return fmt.Errorf("资料检查或迁移失败，未更改安装位置。请确认旧盘已连接，退出旧助手后重试：%w", err)
		}
		return err
	}
	if *check {
		return run(dest, "check.py")
	}
	if remember && flag.NArg() == 0 {
		tmp, e := os.CreateTemp(local, "AuctionViewer-install-*.tmp")
		if e != nil {
			return e
		}
		defer os.Remove(tmp.Name())
		_, e = tmp.WriteString(parent)
		closeErr := tmp.Close()
		if e != nil {
			return e
		}
		if closeErr != nil {
			return closeErr
		}
		if err = os.Rename(tmp.Name(), pref); err != nil {
			return err
		}
	}
	if flag.NArg() == 1 {
		filename, err := filepath.Abs(flag.Arg(0))
		if err != nil {
			return err
		}
		err = run(dest, "app/replay_diagnostic.py", filename)
		fmt.Println("按回车关闭。")
		var line string
		fmt.Scanln(&line)
		return err
	}
	if *installOnly {
		return nil
	}
	fmt.Println("正在启动拍卖助手…")
	cmd := exec.Command(filepath.Join(dest, "runtime", "pythonw.exe"), "-B", "-E", "-s", "-X", "utf8", filepath.Join(dest, "app", "desktop.py"))
	cmd.Dir = dest
	return cmd.Start()
}
func main() {
	syscall.NewLazyDLL("kernel32.dll").NewProc("SetConsoleOutputCP").Call(65001)
	if err := mainTask(); err != nil {
		fmt.Fprintln(os.Stderr, "安装或启动失败。请检查磁盘空间及文件完整性。", err)
		if len(os.Args) == 1 {
			fmt.Println("按回车退出。")
			var s string
			fmt.Scanln(&s)
		}
		os.Exit(1)
	}
}
