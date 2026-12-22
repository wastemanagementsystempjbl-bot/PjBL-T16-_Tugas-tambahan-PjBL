function [v, w, dinding, selesai, n_sampai] = soal2_pengendali(pose, pt, ada, N)
%#codegen
% Blok "Pengendali" Soal 2: go-to-goal + APF, dan Bug2 saat terjebak. Padanan langsung dari program Python.
persistent t mode gi start tref dref vs thit dhit sisi
pos = [pose(1) pose(2)];
if isempty(t)
    t = 0; mode = 1; gi = 1; start = pos; tref = 0; dref = norm(N.goals(1,:) - pos); vs = 1; thit = 0; dhit = 0; sisi = 1;
else
    t = t + N.dt;
end
v = 0; w = 0; dinding = false; selesai = false;
if norm(N.goals(gi,:) - pos) < N.goal_tol && t > 0        % target tercapai -> target berikutnya
    gi = gi + 1;
    if gi > N.n_goal, n_sampai = N.n_goal; gi = N.n_goal; selesai = true; return, end
    start = pos; mode = 1; tref = t; dref = norm(N.goals(gi,:) - pos);
end
n_sampai = gi - 1;
if t > N.t_limit, selesai = true; return, end
g = N.goals(gi,:); d = g - pos; dist = norm(d); c = cos(pose(3)); s = sin(pose(3));
gr = [c*d(1) + s*d(2), -s*d(1) + c*d(2)];
rho = sqrt(sum(pt.^2, 2)); rho(~ada) = inf; ang = atan2(pt(:,2), pt(:,1));
fc = min([rho(abs(ang) < deg2rad(40)); inf]) - N.r_body;  % ruang bebas di depan
aman = min(max((fc - N.d_stop)/(N.d_slow - N.d_stop), 0), 1);

if mode == 1                                              % ---- APF
    if dist < dref - N.stuck_eps, tref = t; dref = dist; end
    fa = N.k_att*gr/max(dist, 1e-9)*min(1, dist/0.5); fr = [0 0];
    for i = 1:16
        if rho(i) < N.rho0 && rho(i) > 1e-3
            fr = fr - N.eta*(1/rho(i) - 1/N.rho0)/rho(i)^2*pt(i,:)/rho(i);
        end
    end
    nr = norm(fr); if nr > N.f_rep_max, fr = fr*N.f_rep_max/nr; nr = N.f_rep_max; end
    f = fa + fr;
    if nr > 1e-9
        f = f + N.k_vortex*vs*[-fr(2) fr(1)];             % arah putar lama dipakai pada langkah ini
        q = (-fr(2)*fa(1) + fr(1)*fa(2))/(nr*max(norm(fa), 1e-9));
        if abs(q) > 0.3, if q > 0, vs = 1; else, vs = -1; end, end
    end
    e = atan2(f(2), f(1));
    w = min(max(N.k_alpha*e, -N.w_max), N.w_max);
    v = min(N.v_max, N.k_rho*dist)*max(0, cos(e))*aman;
    if N.use_bug2 && t - tref > N.stuck_window && fc < N.rho0 + 0.2
        mode = 2; thit = t; dhit = dist; sisi = 1;
        if gr(2) > 0, sisi = -1; end
        if any(ada)
            cy = mean(pt(rho < min(rho) + 0.15, 2));
            if abs(cy) > 0.1, if cy > 0, sisi = 1; else, sisi = -1; end, end
        end
    end
    return
end
dinding = true;                                           % ---- Bug2: ikuti dinding
r2 = rho; r2(pt(:,2)*sisi <= -0.1) = inf;
if all(isinf(r2))
    v = 0.6*N.v_wall; w = sisi*0.5*N.w_max;
else
    m = r2 < min(r2) + 0.15; cc = [mean(pt(m,1)) mean(pt(m,2))]; dd = norm(cc); n = cc/max(dd, 1e-9);
    if sisi > 0, tg = [n(2) -n(1)]; else, tg = [-n(2) n(1)]; end
    u = tg + min(max(N.k_r*(dd - N.d_follow), -1.5), 1.5)*n; e = atan2(u(2), u(1));
    if abs(e) > 0.8*pi, e = -sisi*abs(e); end
    w = min(max(N.k_a*e, -N.w_max), N.w_max); v = N.v_wall*max(0, cos(e));
end
v = v*aman;
ab = g - start; dm = abs(ab(1)*(pos(2) - start(2)) - ab(2)*(pos(1) - start(1)))/max(norm(ab), 1e-9);
da = mod(ang - atan2(gr(2), gr(1)) + pi, 2*pi) - pi;
bebas = ~any(abs(da) < deg2rad(25) & rho < N.d_follow + 0.35);
if dm < N.m_eps && dist < dhit - N.leave_gain && bebas && t - thit > N.min_wall_time
    mode = 1; tref = t; dref = dist;
end
end
