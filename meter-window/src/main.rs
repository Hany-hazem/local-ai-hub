//! A window showing Local AI Hub (http://127.0.0.1:8181/meter): costs less than starting a browser for it.
//! Closing it only closes the window; the models keep running.
use tao::{
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::WindowBuilder,
};
use wry::WebViewBuilder;

fn main() -> wry::Result<()> {
    let url = std::env::args().nth(1).unwrap_or_else(|| "http://127.0.0.1:8181/meter".into());
    // GPU compositing loads the NVIDIA GL stack into WebKit: ~100 MB private memory with it, ~80 MB without (measured);
    // this page is tables and text, so software drawing is plenty. Set WEBKIT_DISABLE_COMPOSITING_MODE=0 to undo.
    if std::env::var_os("WEBKIT_DISABLE_COMPOSITING_MODE").is_none() {
        std::env::set_var("WEBKIT_DISABLE_COMPOSITING_MODE", "1");
    }
    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Local AI Hub")
        .with_inner_size(tao::dpi::LogicalSize::new(1040.0, 860.0))
        .build(&event_loop)
        .expect("window");
    #[cfg(target_os = "linux")]
    let _webview = {
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        WebViewBuilder::new().with_url(&url).build_gtk(window.default_vbox().expect("gtk box"))?
    };
    #[cfg(not(target_os = "linux"))]
    let _webview = WebViewBuilder::new().with_url(&url).build(&window)?;

    event_loop.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        if let Event::WindowEvent { event: WindowEvent::CloseRequested, .. } = event {
            *flow = ControlFlow::Exit;
        }
    });
}
