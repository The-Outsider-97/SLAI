// The native window's start-up page, in the same look as the atlas page's own start-up screen that follows it. The app replaces this page with the atlas as soon
// as the engine is listening; if the engine cannot start (most often because SLAI's environment or its Spatial Agent cannot be used), the app calls
// window.shadowSovereigntyFailed(message) to say why.
(function () {
  var screen = document.getElementById('screen');
  var msg = document.getElementById('msg');
  window.shadowSovereigntyFailed = function (message) {
    screen.classList.add('failed');
    msg.setAttribute('role', 'alert');
    msg.textContent = String(message || 'Shadow Sovereignty could not start.');
    var bar = screen.querySelector('progress');
    if (bar) bar.remove();
  };
  setTimeout(function () {
    if (!screen.classList.contains('failed')) msg.textContent = 'Still starting. Loading the map and the agent can take a while ...';
  }, 8000);
})();
