//! Live video memory readings: what the GPU has, what All-Index holds and what
//! other programs use. DXGI knows this process and the budget Windows gives it;
//! only the performance counters see the use of the whole card.
//! Without them (other systems, old drivers) nothing is reported.

/// Video memory of the GPU the model runs on, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reading {
    pub total: u64,
    /// Held by this process.
    pub own: u64,
    /// Not available to this process.
    pub others: u64,
}

impl Reading {
    /// `used`: the whole card, if known. `budget`: what Windows lets this process use.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn new(total: u64, own: u64, budget: u64, used: Option<u64>) -> Self {
        let over_budget = total.saturating_sub(budget);
        let others = used.map_or(0, |u| u.saturating_sub(own)).max(over_budget).min(total);
        Self { total, own, others }
    }
}

/// LUID in the instance name of a GPU counter
/// (`luid_0x00000000_0x0000C2F5_phys_0`).
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_luid(instance: &str) -> Option<u64> {
    let mut parts = instance.split('_').skip_while(|p| !p.eq_ignore_ascii_case("luid")).skip(1);
    let mut hex = || u32::from_str_radix(parts.next()?.trim_start_matches("0x").trim_start_matches("0X"), 16).ok();
    let (high, low) = (hex()?, hex()?);
    Some((high as u64) << 32 | low as u64)
}

pub use imp::GpuMemory;

#[cfg(windows)]
mod imp {
    use super::{parse_luid, Reading};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO,
    };
    use windows_sys::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
        PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_HCOUNTER, PDH_HQUERY,
    };

    struct Adapter {
        dxgi: IDXGIAdapter3,
        luid: u64,
        total: u64,
    }

    impl Adapter {
        fn info(&self) -> Option<DXGI_QUERY_VIDEO_MEMORY_INFO> {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            unsafe { self.dxgi.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
            Some(info)
        }
        fn own(&self) -> u64 {
            self.info().map_or(0, |i| i.CurrentUsage)
        }
    }

    pub struct GpuMemory {
        adapters: Vec<Adapter>,
        card: Option<CardUse>,
    }

    // SAFETY: DXGI adapters are free-threaded, and the PDH query is only used
    // through `&mut self`.
    unsafe impl Send for GpuMemory {}
    unsafe impl Sync for GpuMemory {}

    impl GpuMemory {
        /// Can take a moment (loads the performance counters).
        pub fn open() -> Option<Self> {
            let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
            let mut adapters = Vec::new();
            for i in 0.. {
                let Ok(a) = (unsafe { factory.EnumAdapters1(i) }) else { break };
                let Ok(d) = (unsafe { a.GetDesc1() }) else { continue };
                // Integrated GPUs have next to no memory of their own.
                if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || d.DedicatedVideoMemory < 1 << 30 {
                    continue;
                }
                let Ok(dxgi) = a.cast::<IDXGIAdapter3>() else { continue };
                let luid = (d.AdapterLuid.HighPart as u32 as u64) << 32 | d.AdapterLuid.LowPart as u64;
                adapters.push(Adapter { dxgi, luid, total: d.DedicatedVideoMemory as u64 });
            }
            (!adapters.is_empty()).then(|| Self { adapters, card: CardUse::open() })
        }

        /// ONNX Runtime picks the GPU: it is the one this process fills most.
        fn adapter(&self) -> Option<&Adapter> {
            self.adapters.iter().max_by_key(|a| a.own())
        }

        /// Only what this process holds; takes microseconds.
        pub fn own(&self) -> u64 {
            self.adapter().map_or(0, |a| a.own())
        }

        pub fn read(&mut self) -> Option<Reading> {
            let used = self.card.as_mut().and_then(|c| c.read());
            let a = self.adapter()?;
            let info = a.info()?;
            let card = used.and_then(|u| u.iter().filter(|(l, _)| *l == a.luid).map(|(_, b)| *b).reduce(|x, y| x + y));
            Some(Reading::new(a.total, info.CurrentUsage, info.Budget, card))
        }
    }

    /// `\GPU Adapter Memory(*)\Dedicated Usage`: every program together.
    struct CardUse {
        query: PDH_HQUERY,
        counter: PDH_HCOUNTER,
    }

    impl CardUse {
        fn open() -> Option<Self> {
            let path: Vec<u16> = "\\GPU Adapter Memory(*)\\Dedicated Usage\0".encode_utf16().collect();
            let mut this = Self { query: std::ptr::null_mut(), counter: std::ptr::null_mut() };
            unsafe {
                if PdhOpenQueryW(std::ptr::null(), 0, &mut this.query) != 0 {
                    return None;
                }
                (PdhAddEnglishCounterW(this.query, path.as_ptr(), 0, &mut this.counter) == 0).then_some(this)
            }
        }

        /// (LUID, bytes) of each GPU.
        fn read(&mut self) -> Option<Vec<(u64, u64)>> {
            const ITEM: usize = std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            unsafe {
                if PdhCollectQueryData(self.query) != 0 {
                    return None;
                }
                let (mut size, mut count) = (0u32, 0u32);
                PdhGetFormattedCounterArrayW(self.counter, PDH_FMT_LARGE, &mut size, &mut count, std::ptr::null_mut());
                if size == 0 {
                    return None;
                }
                // The names are stored behind the items, in the same buffer.
                let mut buf: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> = Vec::with_capacity((size as usize).div_ceil(ITEM));
                if PdhGetFormattedCounterArrayW(self.counter, PDH_FMT_LARGE, &mut size, &mut count, buf.as_mut_ptr()) != 0 {
                    return None;
                }
                buf.set_len(count as usize);
                let out = buf.iter().filter(|i| i.FmtValue.CStatus <= 1 && !i.szName.is_null()).filter_map(|i| {
                    let len = (0..).take_while(|&n| *i.szName.add(n) != 0).count();
                    let name = String::from_utf16_lossy(std::slice::from_raw_parts(i.szName, len));
                    Some((parse_luid(&name)?, i.FmtValue.Anonymous.largeValue.max(0) as u64))
                });
                Some(out.collect())
            }
        }
    }

    impl Drop for CardUse {
        fn drop(&mut self) {
            if !self.query.is_null() {
                unsafe { PdhCloseQuery(self.query) };
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    /// No readings on this system.
    pub enum GpuMemory {}

    impl GpuMemory {
        pub fn open() -> Option<Self> {
            None
        }
        pub fn own(&self) -> u64 {
            match *self {}
        }
        pub fn read(&mut self) -> Option<super::Reading> {
            match *self {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    #[test]
    fn others_are_the_rest_of_the_card_or_what_windows_withholds() {
        let r = |own, budget, used| Reading::new(16 * GB, own * GB, budget * GB, used).others / GB;
        assert_eq!(r(3, 15, Some(11 * GB)), 8, "the counters see Unreal, the budget doesn't");
        assert_eq!(r(3, 15, None), 1);
        assert_eq!(r(3, 6, Some(4 * GB)), 10, "a small budget counts too");
        assert_eq!(r(3, 16, Some(2 * GB)), 0, "counters lag behind");
    }

    #[test]
    fn counter_instances_name_the_gpu() {
        assert_eq!(parse_luid("luid_0x00000001_0x0000C2F5_phys_0"), Some(0x1_0000_C2F5));
        assert_eq!(parse_luid("pid_12_luid_0x00000000_0x0000ABCD_phys_0"), Some(0xABCD));
        assert_eq!(parse_luid("_Total"), None);
    }

    /// CI has no GPU, but the calls must work there and never fail loudly.
    #[test]
    fn reading_is_safe_on_any_pc() {
        if let Some(mut m) = GpuMemory::open() {
            for _ in 0..3 {
                let r = m.read().unwrap();
                assert!(r.others <= r.total, "{r:?}");
                println!("{r:?}, own {}", m.own());
            }
        }
    }
}
