document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('main table').forEach((table, index) => {
    if (table.parentElement.classList.contains('table-responsive')) return;
    const region = document.createElement('div');
    region.className = 'table-responsive';
    if ((table.rows[0]?.cells.length || 0) > 2) region.classList.add('table-wide');
    region.tabIndex = 0;
    region.setAttribute('role', 'region');
    region.setAttribute('aria-label', `Scrollable table ${index + 1}`);
    table.before(region);
    region.append(table);
  });
  document.querySelectorAll('main math[display="block"]').forEach((math, index) => {
    if (math.parentElement.classList.contains('equation-scroll')) return;
    const region = document.createElement('div');
    region.className = 'equation-scroll';
    region.tabIndex = 0;
    region.setAttribute('role', 'region');
    region.setAttribute('aria-label', `Scrollable equation ${index + 1}`);
    math.before(region);
    region.append(math);
  });
});
