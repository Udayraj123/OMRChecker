/**
 * Help overlay open/close DOM helpers.
 * Boot owns the overlay element refs and keyboard actions.
 */

export function isHelpOpen(overlay) {
  return Boolean(overlay && overlay.classList.contains("open"));
}

export function openHelp(overlay) {
  if (overlay) overlay.classList.add("open");
}

export function closeHelp(overlay) {
  if (overlay) overlay.classList.remove("open");
}

export function toggleHelp(overlay) {
  if (isHelpOpen(overlay)) closeHelp(overlay);
  else openHelp(overlay);
}

/**
 * Wire help open/close buttons and backdrop click.
 * @returns {{ open: () => void, close: () => void, toggle: () => void, isOpen: () => boolean }}
 */
export function wireHelpOverlay({ overlay, openBtn, closeBtn }) {
  const api = {
    open: () => openHelp(overlay),
    close: () => closeHelp(overlay),
    toggle: () => toggleHelp(overlay),
    isOpen: () => isHelpOpen(overlay),
  };
  if (openBtn) openBtn.onclick = () => api.toggle();
  if (closeBtn) closeBtn.onclick = () => api.close();
  if (overlay) {
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) api.close();
    });
  }
  return api;
}
