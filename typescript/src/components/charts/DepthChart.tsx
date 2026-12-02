/**
 * @module components/charts/DepthChart
 * @description Dependency-free SVG market-depth chart (cumulative bid/ask
 * volume against price).
 */
import { useMemo } from "react";

/**
 * One aggregated price level. Structurally compatible with the arena's
 * `PriceLevel` (extra fields such as `orders` are ignored).
 */
interface DepthLevel {
    /** Level price. */
    price: number;
    /** Total resting quantity at this price. */
    total_quantity: number;
}

/**
 * Props for {@link DepthChart}.
 */
interface DepthChartProps {
    /** Bid levels in any order; the chart sorts them best (highest) first. */
    bids: DepthLevel[];
    /** Ask levels in any order; the chart sorts them best (lowest) first. */
    asks: DepthLevel[];
    /**
     * Declared for a fixed y-axis ceiling but currently ignored: the y-axis
     * always scales to the larger cumulative side plus 10% headroom.
     */
    maxVolume?: number;
    /** Chart height in pixels (default `100`). Width always fills the parent. */
    height?: number;
}

/**
 * Market-depth chart: green area for cumulative bid volume, red area for
 * cumulative ask volume, with price on the x-axis.
 *
 * Rendered as a single SVG with a `0 0 100 100` viewBox and
 * `preserveAspectRatio="none"`, so it stretches to any container without a
 * charting library. There are no axes, labels or tooltips; it is meant as a
 * compact visual next to a textual order book (see `OrderBookWidget`).
 * Renders empty polygons when both sides are empty.
 *
 * @param props - Book levels and sizing (see `DepthChartProps`).
 *
 * @example
 * ```tsx
 * <DepthChart
 *   bids={[{ price: 0.49, total_quantity: 120 }, { price: 0.48, total_quantity: 300 }]}
 *   asks={[{ price: 0.51, total_quantity: 90 }, { price: 0.52, total_quantity: 250 }]}
 *   height={200}
 * />
 * ```
 */
export function DepthChart({ bids, asks, height = 100 }: DepthChartProps) {
    // Layout (standard exchange depth chart):
    //   x-axis = price, increasing left to right; y-axis = cumulative volume.
    //   Bids (green) sit left of the spread, asks (red) right of it; the two
    //   areas meet around the mid price.
    //   Volume accumulates outward from the best price: each side is lowest at
    //   its best level and rises toward its worst level (away from the mid).
    // Points are computed in a 0-100 x 0-100 space matching the SVG viewBox.

    const data = useMemo(() => {
        if (bids.length === 0 && asks.length === 0) return { bidPoints: "", askPoints: "" };

        const sortedBids = [...bids].sort((a, b) => b.price - a.price); // Best bid first (High)
        const sortedAsks = [...asks].sort((a, b) => a.price - b.price); // Best ask first (Low)

        // Calculate accumulation
        const bidData: { price: number; accVol: number }[] = [];
        let bVol = 0;
        sortedBids.forEach(b => {
            bVol += b.total_quantity;
            bidData.push({ price: b.price, accVol: bVol });
        });

        const askData: { price: number; accVol: number }[] = [];
        let aVol = 0;
        sortedAsks.forEach(a => {
            aVol += a.total_quantity;
            askData.push({ price: a.price, accVol: aVol });
        });

        const maxCumVol = Math.max(bVol, aVol) * 1.1; // Add padding

        if (bidData.length === 0 && askData.length === 0) return { bidPoints: "", askPoints: "" };

        // Determine Ends of Price Scale
        const bestBid = sortedBids[0]?.price || 0;
        const worstBid = sortedBids[sortedBids.length - 1]?.price || bestBid * 0.9;
        const bestAsk = sortedAsks[0]?.price || bestBid;
        const worstAsk = sortedAsks[sortedAsks.length - 1]?.price || bestAsk * 1.1;

        const minPrice = Math.min(worstBid, worstAsk * 0.9); // roughly
        const maxPrice = Math.max(worstAsk, bestBid * 1.1);

        // Coordinate Mapping
        // X: Price (Min -> Max)
        // Y: Volume (0 -> MaxCumVol)
        const getX = (p: number) => ((p - minPrice) / (maxPrice - minPrice)) * 100;
        const getY = (v: number) => 100 - (v / maxCumVol) * 100; // SVG Y is top-down

        // Bid area polygon: start on the baseline (y=100) under the best bid,
        // trace the cumulative curve from (bestBid, size of best level) out to
        // (worstBid, total bid volume), then drop back to the baseline under
        // the worst bid so the polygon fill covers the area under the curve.
        let bidPoints = "";
        if (bidData.length > 0) {
            bidPoints += `${getX(bidData[0].price)},100 `; // Start bottom at best bid
            bidData.forEach((pt) => {
                bidPoints += `${getX(pt.price)},${getY(pt.accVol)} `;
            });
            bidPoints += `${getX(bidData[bidData.length - 1].price)},100`; // Close to bottom at worst bid
        }

        // Ask area polygon: same construction, mirrored to the right of the spread.
        let askPoints = "";
        if (askData.length > 0) {
            askPoints += `${getX(askData[0].price)},100 `; // Start bottom at best ask
            askData.forEach((pt) => {
                askPoints += `${getX(pt.price)},${getY(pt.accVol)} `;
            });
            askPoints += `${getX(askData[askData.length - 1].price)},100`; // Close to bottom at worst ask
        }

        return { bidPoints, askPoints };
    }, [bids, asks]);

    return (
        <div className="w-full relative select-none" style={{ height }}>
            <svg width="100%" height="100%" viewBox="0 0 100 100" preserveAspectRatio="none">
                <defs>
                    <linearGradient id="bidGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#10b981" stopOpacity={0.5} />
                        <stop offset="100%" stopColor="#10b981" stopOpacity={0.1} />
                    </linearGradient>
                    <linearGradient id="askGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#f43f5e" stopOpacity={0.5} />
                        <stop offset="100%" stopColor="#f43f5e" stopOpacity={0.1} />
                    </linearGradient>
                </defs>

                {/* Grid Lines (Optional) */}
                <line x1="0" y1="50" x2="100" y2="50" stroke="#1e293b" strokeWidth="0.5" strokeDasharray="2" />

                {/* Bids */}
                <polygon points={data.bidPoints} fill="url(#bidGradient)" stroke="#10b981" strokeWidth="0.5" />

                {/* Asks */}
                <polygon points={data.askPoints} fill="url(#askGradient)" stroke="#f43f5e" strokeWidth="0.5" />
            </svg>
        </div>
    );
}
