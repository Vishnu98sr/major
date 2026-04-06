// ===================================
// LearnSmart AI – script.js
// Compare feature + Bookmark AJAX
// ===================================

// --- Compare Feature ---
let compareIds = new Set();
let compareTitles = {};

function updateCompareBar() {
    const bar = document.getElementById('compare-bar');
    const countEl = document.getElementById('compare-count');
    if (!bar || !countEl) return;

    countEl.textContent = compareIds.size;
    if (compareIds.size >= 2) {
        bar.classList.remove('d-none');
    } else {
        bar.classList.add('d-none');
    }
}

function clearCompare() {
    compareIds.clear();
    compareTitles = {};
    document.querySelectorAll('.compare-checkbox').forEach(cb => cb.checked = false);
    updateCompareBar();
}

function goCompare() {
    if (compareIds.size < 2) {
        alert('Please select at least 2 courses to compare.');
        return;
    }
    const ids = Array.from(compareIds).join(',');
    window.location.href = `/compare?ids=${ids}`;
}

// Attach listeners to compare checkboxes
document.addEventListener('DOMContentLoaded', function () {

    // ---- Compare Checkboxes ----
    document.querySelectorAll('.compare-checkbox').forEach(function (cb) {
        cb.addEventListener('change', function () {
            const id = parseInt(this.dataset.id);
            const title = this.dataset.title || `Course ${id}`;

            if (this.checked) {
                if (compareIds.size >= 3) {
                    alert('You can compare up to 3 courses at a time.');
                    this.checked = false;
                    return;
                }
                compareIds.add(id);
                compareTitles[id] = title;
            } else {
                compareIds.delete(id);
                delete compareTitles[id];
            }
            updateCompareBar();
        });
    });

    // ---- Bookmark AJAX ----
    document.querySelectorAll('.bookmark-form').forEach(function (form) {
        form.addEventListener('submit', function (e) {
            e.preventDefault();
            const btn = form.querySelector('.bookmark-btn');
            const url = form.getAttribute('action');

            fetch(url, {
                method: 'POST',
                headers: {
                    'X-Requested-With': 'XMLHttpRequest',
                    'Content-Type': 'application/x-www-form-urlencoded'
                }
            })
            .then(res => res.json())
            .then(data => {
                if (data.bookmarked) {
                    btn.classList.remove('btn-outline-danger');
                    btn.classList.add('btn-danger');
                    btn.title = 'Remove Bookmark';
                } else {
                    btn.classList.remove('btn-danger');
                    btn.classList.add('btn-outline-danger');
                    btn.title = 'Bookmark';
                }
            })
            .catch(() => {
                // Fallback: plain submit
                form.submit();
            });
        });
    });

    // ---- Auto-dismiss flash messages after 4s ----
    setTimeout(function () {
        document.querySelectorAll('.alert.alert-dismissible').forEach(function (el) {
            const bsAlert = new bootstrap.Alert(el);
            bsAlert.close();
        });
    }, 4000);

});
