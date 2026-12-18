(() => {
  const $ = id => document.getElementById(id);
  const film = $('film');
  $('print').hidden = false;
  $('print').addEventListener('click', () => window.print());
  const tools = [...document.querySelectorAll('.mast button.tool')];
  const chapters = [...document.querySelectorAll('.chapter')];
  const rail = [...document.querySelectorAll('.rail a')];
  let selected;
  function show(which) {
    selected = which;
    for (const button of tools) {
      button.setAttribute('aria-expanded', String(which === button));
      $(button.getAttribute('aria-controls')).hidden = button !== which;
    }
    if (!$('search').hidden) {
      $('query').focus();
      $('query').select();
    }
  }
  for (const button of tools) {
    button.addEventListener('click', () => show(button === selected ? null : button));
  }
  document.addEventListener('click', event => {
    if (!event.target.closest('.mast') || event.target.closest('a')) show(null);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && selected) {
      selected.focus();
      show(null);
    }
  });
  function find() {
    const query = $('query').value.trim().toLowerCase();
    const out = $('results');
    out.replaceChildren();
    for (const chapter of chapters) {
      const sectionText = chapter.id === 'tests'
        ? chapter.textContent + document.querySelector('.evidence').textContent
        : chapter.textContent;
      if (!sectionText.toLowerCase().includes(query)) continue;
      const link = document.createElement('a');
      link.href = '#' + chapter.id;
      link.textContent = chapter.querySelector('h2').textContent;
      out.append(link);
    }
    if (!out.childElementCount) out.textContent = 'No matching sections';
  }
  find();
  $('query').addEventListener('input', find);
  $('query').addEventListener('keydown', event => {
    if (event.key === 'Enter') $('results').querySelector('a')?.click();
  });
  const speeds = [...document.querySelectorAll('.speeds button')];
  for (const option of speeds) {
    option.addEventListener('click', () => {
      film.defaultPlaybackRate = film.playbackRate = parseFloat(option.textContent);
    });
  }
  film.addEventListener('ratechange', () => {
    for (const option of speeds) option.setAttribute('aria-pressed', String(parseFloat(option.textContent) === film.playbackRate));
  });
  function updateRail() {
    let active = '#start';
    for (const chapter of chapters) {
      if (chapter.getBoundingClientRect().top < 130) active = '#' + chapter.id;
    }
    if (window.scrollY + innerHeight >= document.documentElement.scrollHeight - 1) active = '#try';
    for (const link of rail) {
      if (link.hash === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }
  addEventListener('scroll', updateRail, {passive: true});
  addEventListener('resize', updateRail);
  updateRail();
})();
