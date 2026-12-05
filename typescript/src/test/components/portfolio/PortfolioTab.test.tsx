import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import PortfolioTab from "../../../components/portfolio/PortfolioTab";

describe("PortfolioTab", () => {
    it("colors the header from the summed unrealized P&L", () => {
        render(<PortfolioTab />);

        const header = screen.getByText(/\+\$224\.35 \(\+0\.25%\)/);
        expect(header).toHaveClass("text-emerald-400");
    });
});
