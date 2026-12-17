// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HoldButton, IconSwap, ProgressButton, Slider, rubberband, stagePath } from ".";
import { glideFrames } from "./math";

// each test starts with a clean page
afterEach(cleanup);

// rubber band math
describe("rubberband", () => {
  it("gives back less the further you pull and never passes the limit", () => {
    expect(rubberband(0)).toBe(0);
    const near = rubberband(10);
    const far = rubberband(200);
    expect(near).toBeGreaterThan(0);
    expect(far).toBeGreaterThan(near);
    expect(far).toBeLessThan(18);
    expect(rubberband(-50)).toBeCloseTo(-rubberband(50));
  });
});

// the staged focus clip path
describe("stagePath", () => {
  it("cuts one hole per line box and skips empty boxes", () => {
    const path = stagePath(
      [
        { left: 10, top: 20, width: 100, height: 20 },
        { left: 10, top: 44, width: 60, height: 20 },
        { left: 0, top: 0, width: 0, height: 0 },
      ],
      390,
      844,
    );
    expect(path.startsWith('path(evenodd, "M0 0H390V844H0Z')).toBe(true);
    // the outer box plus two holes
    expect(path.match(/Z/g)).toHaveLength(3);
  });
});

// hold to confirm, driven by fake frames
describe("HoldButton", () => {
  // a manual frame clock so the hold can be stepped through
  let frames: FrameRequestCallback[] = [];
  let now = 0;
  beforeEach(() => {
    frames = [];
    now = 0;
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      frames.push(cb);
      return frames.length;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});
    vi.spyOn(performance, "now").mockImplementation(() => now);
  });
  afterEach(() => vi.restoreAllMocks());

  // runs the queued frames, ms apart each
  function step(times: number, ms = 50) {
    for (let i = 0; i < times; i++) {
      now += ms;
      const run = frames;
      frames = [];
      act(() => run.forEach((cb) => cb(now)));
    }
  }

  it("confirms only after a full hold, and a let go drains instead of confirming", () => {
    const onConfirm = vi.fn();
    render(
      <HoldButton label="Hold to sign out" onConfirm={onConfirm} holdMs={500}>
        Sign out
      </HoldButton>,
    );
    const btn = screen.getByRole("button", { name: "Hold to sign out" });

    // half a hold, then let go
    fireEvent.keyDown(btn, { key: " " });
    step(5);
    fireEvent.keyUp(btn, { key: " " });
    step(20);
    expect(onConfirm).not.toHaveBeenCalled();

    // a full hold confirms once
    fireEvent.keyDown(btn, { key: " " });
    step(12);
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("picks up from where the drain is when grabbed again", () => {
    const onConfirm = vi.fn();
    render(
      <HoldButton label="Hold to remove" onConfirm={onConfirm} holdMs={1000}>
        Remove
      </HoldButton>,
    );
    const btn = screen.getByRole("button", { name: "Hold to remove" });
    // 800ms held, a short let go, then 500ms more is enough because it kept most of its fill
    fireEvent.keyDown(btn, { key: "Enter" });
    step(16);
    fireEvent.keyUp(btn, { key: "Enter" });
    step(2);
    fireEvent.keyDown(btn, { key: "Enter" });
    step(10);
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("shows the hold hint after a quick tap", () => {
    render(
      <HoldButton label="Hold to sign out" onConfirm={() => {}}>
        Sign out
      </HoldButton>,
    );
    const btn = screen.getByRole("button", { name: "Hold to sign out" });
    fireEvent.keyDown(btn, { key: " " });
    fireEvent.keyUp(btn, { key: " " });
    expect(screen.getByText("Press and hold")).toBeTruthy();
  });
});

// the progress button walks idle, working, done
describe("ProgressButton", () => {
  it("shows the working label while the job runs and the done label after", async () => {
    let finish: () => void = () => {};
    const job = () => new Promise<void>((res) => (finish = res));
    render(
      <ProgressButton onRun={job} workingLabel="Sending" doneLabel="Sent">
        Send link
      </ProgressButton>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Send link" }));
    expect(screen.getByRole("button", { name: "Sending" }).getAttribute("aria-busy")).toBe("true");
    await act(async () => finish());
    expect(screen.getByRole("button", { name: "Sent" })).toBeTruthy();
  });
});

// the icon swap shows the newest child
describe("IconSwap", () => {
  it("swaps to the new content", () => {
    function Harness() {
      const [on, setOn] = useState(false);
      return (
        <button type="button" onClick={() => setOn((v) => !v)}>
          <IconSwap swapKey={on ? "pause" : "play"}>{on ? "Pause" : "Play"}</IconSwap>
        </button>
      );
    }
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    expect(screen.getByRole("button", { name: "Pause" })).toBeTruthy();
  });
});

// the slider works by keyboard and clamps at the ends
describe("Slider", () => {
  it("steps with the arrows and stops at the ends", () => {
    function Harness() {
      const [v, setV] = useState(1);
      return <Slider label="Seek" value={v} max={3} onChange={setV} />;
    }
    render(<Harness />);
    const s = screen.getByRole("slider", { name: "Seek" });
    fireEvent.keyDown(s, { key: "ArrowRight" });
    expect(s.getAttribute("aria-valuenow")).toBe("2");
    fireEvent.keyDown(s, { key: "End" });
    fireEvent.keyDown(s, { key: "ArrowRight" });
    expect(s.getAttribute("aria-valuenow")).toBe("3");
    fireEvent.keyDown(s, { key: "Home" });
    expect(s.getAttribute("aria-valuenow")).toBe("0");
  });
});

// a fast second tap while it's working or just done doesn't run the job again
describe("ProgressButton double taps", () => {
  it("runs the job once", async () => {
    const job = vi.fn(() => Promise.resolve());
    render(<ProgressButton onRun={job}>Send link</ProgressButton>);
    const btn = screen.getByRole("button");
    fireEvent.click(btn);
    fireEvent.click(btn);
    await act(async () => {});
    fireEvent.click(btn);
    expect(job).toHaveBeenCalledTimes(1);
  });
});

// screen readers click without holding: first click arms, second confirms
describe("HoldButton with a screen reader", () => {
  it("confirms on a second activation", () => {
    const onConfirm = vi.fn();
    render(
      <HoldButton label="Hold to sign out" onConfirm={onConfirm}>
        Sign out
      </HoldButton>,
    );
    const btn = screen.getByRole("button", { name: "Hold to sign out" });
    fireEvent.click(btn, { detail: 0 });
    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByText("Activate again to confirm")).toBeTruthy();
    fireEvent.click(btn, { detail: 0 });
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it("ignores a normal mouse click", () => {
    const onConfirm = vi.fn();
    render(
      <HoldButton label="Hold to sign out" onConfirm={onConfirm}>
        Sign out
      </HoldButton>,
    );
    const btn = screen.getByRole("button", { name: "Hold to sign out" });
    fireEvent.click(btn, { detail: 1 });
    fireEvent.click(btn, { detail: 1 });
    expect(onConfirm).not.toHaveBeenCalled();
  });
});

// the pill's front edge gets there before its back edge
describe("glideFrames", () => {
  it("stretches toward the new tab first, then catches up", () => {
    const frames = glideFrames({ left: 0, top: 0, width: 50, height: 40 }, { left: 100, top: 0, width: 50, height: 40 });
    const mid = frames[Math.round(frames.length / 4)];
    // partway through the pill is wider than either tab, its right edge ran ahead
    expect(parseFloat(String(mid.width))).toBeGreaterThan(50);
    const end = frames[frames.length - 1];
    expect(end.left).toBe("100px");
    expect(end.width).toBe("50px");
  });
});

// a button that follows the screen's own pending flag
describe("ProgressButton following pending", () => {
  it("works while pending and shows done after", () => {
    const { rerender } = render(
      <ProgressButton pending={false} workingLabel="Saving" doneLabel="Saved">
        Save
      </ProgressButton>,
    );
    rerender(
      <ProgressButton pending={true} workingLabel="Saving" doneLabel="Saved">
        Save
      </ProgressButton>,
    );
    expect(screen.getByRole("button", { name: "Saving" }).getAttribute("aria-busy")).toBe("true");
    rerender(
      <ProgressButton pending={false} workingLabel="Saving" doneLabel="Saved">
        Save
      </ProgressButton>,
    );
    expect(screen.getByRole("button", { name: "Saved" })).toBeTruthy();
  });
});

