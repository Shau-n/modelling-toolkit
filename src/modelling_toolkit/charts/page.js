"use strict";

// This runs before the page has loaded. Lists answer at once, because a large page can take seconds
// to arrive and a choice made meanwhile would be lost.
document.documentElement.classList.add("js"); // shows the hints and buttons that need a script
{
  const lists = () => document.querySelectorAll(".choose");
  const show = (list, id) => {
    const wanted = document.getElementById(id);
    for (const button of list.querySelectorAll("nav button")) {
      button.setAttribute("aria-pressed", button.dataset.shows === id);
    }
    const menu = list.querySelector("select");
    if (menu) menu.value = id;
    const input = list.querySelector(`input[value="${id}"]`); // for readers who ask for no scripts
    if (input) input.checked = true;
    if (!wanted) { // it has not arrived, so the one before stays until it does
      if (document.readyState === "loading") setTimeout(again, 100);
      return;
    }
    list.querySelectorAll("section").forEach((each) => { each.hidden = each !== wanted; });
  };
  const again = () => lists().forEach((list) =>
    show(list, list.querySelector('[aria-pressed="true"]').dataset.shows));

  document.addEventListener("click", (event) => {
    const button = event.target.closest?.(".choose nav button");
    if (button) show(button.closest(".choose"), button.dataset.shows);
  });
  document.addEventListener("change", (event) => {
    const list = event.target.closest?.(".choose");
    if (list && event.target.matches("select, input")) show(list, event.target.value);
  });
  document.addEventListener("DOMContentLoaded", again);
  addEventListener("pageshow", again); // browsers may put back an earlier choice in the menu alone
}

document.addEventListener("DOMContentLoaded", () => {
  const box = document.getElementById("tip");
  const every = (selector, inside = document) => [...inside.querySelectorAll(selector)];
  let shown = null;

  const hide = () => {
    shown?.classList.remove("on");
    shown = null;
    box.hidden = true;
  };

  const show = (area) => {
    if (area === shown) return;
    hide();
    shown = area;
    area.classList.add("on");
    box.replaceChildren(...area.getAttribute("aria-label").split("\n").map((text) =>
      Object.assign(document.createElement("div"), { textContent: text })));
    box.hidden = false;
    const at = area.getBoundingClientRect();
    const left = at.left + at.width / 2 - box.offsetWidth / 2;
    box.style.left = `${Math.max(8, Math.min(innerWidth - box.offsetWidth - 8, left))}px`;
    const above = at.top - box.offsetHeight - 8;
    const below = Math.min(at.bottom + 8, innerHeight - box.offsetHeight - 8);
    box.style.top = `${above > 8 ? above : below}px`;
  };

  // The dot nearest to the pointer, so that nobody has to hit it exactly.
  const nearest = (svg, event) => {
    if (event.target.matches?.(".tips > rect")) return event.target;
    let best = null, least = 28;
    for (const dot of every(".tips > circle", svg)) {
      const at = dot.getBoundingClientRect();
      const far = Math.hypot(at.left + at.width / 2 - event.clientX,
        at.top + at.height / 2 - event.clientY);
      if (far < least) [best, least] = [dot, far];
    }
    return best;
  };

  for (const svg of every("figure svg")) {
    const areas = every(".tips > *", svg);
    const point = (event) => {
      const found = nearest(svg, event);
      if (found) show(found); else hide();
    };
    svg.addEventListener("pointermove", point);
    svg.addEventListener("pointerdown", point);
    svg.addEventListener("pointerleave", (event) => {
      if (event.pointerType === "mouse") hide();
    });
    // On the parent, because Chrome lets Tab stop at an SVG that listens for focus itself.
    svg.parentElement.addEventListener("focusin", (event) => {
      if (areas.includes(event.target)) show(event.target);
    });
    svg.parentElement.addEventListener("focusout", hide);
    svg.parentElement.addEventListener("keydown", (event) => {
      const now = areas.indexOf(document.activeElement);
      const moves = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
      let next = now + (moves[event.key] ?? 0);
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = areas.length - 1;
      if (event.key === "Escape") hide();
      if (now < 0 || next === now || !areas[next]) return;
      event.preventDefault();
      areas[now].tabIndex = -1;
      areas[next].tabIndex = 0;
      areas[next].focus();
    });
  }
  addEventListener("scroll", hide, { passive: true, capture: true });
  addEventListener("pointerdown", (event) => {
    if (!event.target.closest?.("figure svg")) hide();
  });

  for (const figure of every("[data-zooms]")) {
    for (const svg of every("svg", figure)) {
      const start = svg.getAttribute("viewBox").split(/\s+/).map(Number);
      let view = [...start], held = null;
      const draw = () => {
        const [, , wide, high] = view;
        view[0] = Math.max(start[0], Math.min(start[0] + start[2] - wide, view[0]));
        view[1] = Math.max(start[1], Math.min(start[1] + start[3] - high, view[1]));
        svg.setAttribute("viewBox", view.join(" "));
      };
      const scale = (by) => {
        hide();
        if (!by) view = [...start];
        const share = Math.max(0.05, Math.min(1, (view[2] / start[2]) * by || 1));
        const middle = [view[0] + view[2] / 2, view[1] + view[3] / 2];
        view[2] = start[2] * share;
        view[3] = start[3] * share;
        view[0] = middle[0] - view[2] / 2;
        view[1] = middle[1] - view[3] / 2;
        draw();
      };
      every("[data-zoom]", figure).forEach((button) =>
        button.addEventListener("click", () => scale(Number(button.dataset.zoom))));
      svg.addEventListener("wheel", (event) => {
        if (!event.ctrlKey && !event.metaKey) return; // plain scrolling still moves the page
        event.preventDefault();
        scale(event.deltaY > 0 ? 1.15 : 0.87);
      }, { passive: false });
      svg.addEventListener("pointerdown", (event) => { held = [event.clientX, event.clientY]; });
      addEventListener("pointerup", () => { held = null; });
      svg.addEventListener("pointermove", (event) => {
        if (!held || view[2] === start[2]) return;
        hide();
        const size = svg.getBoundingClientRect();
        view[0] -= ((event.clientX - held[0]) / size.width) * view[2];
        view[1] -= ((event.clientY - held[1]) / size.height) * view[3];
        held = [event.clientX, event.clientY];
        draw();
      });
    }
  }
});
