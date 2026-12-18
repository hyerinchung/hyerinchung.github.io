(function () {
  var nav = document.querySelector('.nav');
  if (nav) {
    var onScroll = function () { nav.classList.toggle('scrolled', window.scrollY > 8); };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  var items = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
      });
    }, { rootMargin: '0px 0px -8% 0px' });
    items.forEach(function (el) { io.observe(el); });
  } else {
    items.forEach(function (el) { el.classList.add('in'); });
  }

  // Project filter on the home page
  var filters = document.querySelector('[data-filters]');
  if (filters) {
    filters.addEventListener('click', function (e) {
      var b = e.target.closest('button');
      if (!b) return;
      var f = b.getAttribute('data-f');
      filters.querySelectorAll('button').forEach(function (x) { x.setAttribute('aria-pressed', String(x === b)); });
      document.querySelectorAll('[data-cat]').forEach(function (card) {
        var show = f === 'all' || card.getAttribute('data-cat').split(' ').indexOf(f) > -1;
        card.hidden = !show;
        if (show) card.classList.add('in');
      });
    });
  }

  // Reading progress bar on case-study pages, attached to the bottom edge of the sticky nav
  var article = document.querySelector('.prose');
  if (nav && article && document.querySelector('.article-head')) {
    var track = document.createElement('div');
    track.className = 'read-progress';
    track.setAttribute('role', 'progressbar');
    track.setAttribute('aria-label', 'Reading progress');
    track.setAttribute('aria-valuemin', '0');
    track.setAttribute('aria-valuemax', '100');
    var bar = document.createElement('span');
    track.appendChild(bar);
    nav.appendChild(track);

    var ticking = false;
    var update = function () {
      ticking = false;
      var start = article.getBoundingClientRect().top + window.scrollY - nav.offsetHeight;
      var end = start + article.offsetHeight - window.innerHeight + nav.offsetHeight;
      var p = end > start ? (window.scrollY - start) / (end - start) : 1;
      if (window.scrollY <= 0) p = 0;
      p = Math.max(0, Math.min(1, p));
      bar.style.transform = 'scaleX(' + p + ')';
      track.setAttribute('aria-valuenow', String(Math.round(p * 100)));
    };
    var request = function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } };
    window.addEventListener('scroll', request, { passive: true });
    window.addEventListener('resize', request);
    window.addEventListener('load', request);
    update();
  }

  var y = document.getElementById('year');
  if (y) y.textContent = new Date().getFullYear();
})();
