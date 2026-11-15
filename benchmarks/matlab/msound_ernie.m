function msound_ernie(fin, fout)
% mSOUND FSMDM run for the k-Wave / FUSWarp comparison (called by benchmarks/msound_ernie.py).
%
% fin  (HDF5, written by msound_ernie.py):
%   poro              porosity on the script grid, planes in march order (source plane first) [nx ny nz+1]
%   src               complex source plane (exact free field of the bowl, exp(+i w t) convention) [nx ny]
%   dx                grid spacing [m];  freq  drive frequency [Hz]
%   c, rho, ca        (brain, bone) sound speed [m/s], density [kg/m^3], absorption [dB/(MHz^cb cm)]
%   cb                absorption power-law exponent (2: no dispersion)
%   reflection_order, correction (1: MMDM correction for strong heterogeneity), run_water
% fout: p_head, p_water = |P| / sqrt(2) (single), t_head, t_water = solver wall times [s], settings
%
% The mSOUND toolbox (ext/mSOUND) must be on the path; it is used unchanged.

S = struct();
for k = {'poro', 'src_re', 'src_im', 'dx', 'freq', 'c', 'rho', 'ca', 'cb', 'reflection_order', 'correction', 'run_water'}
    S.(k{1}) = h5read(fin, ['/' k{1}]);
end
S.src = complex(S.src_re, S.src_im);
S = rmfield(S, {'src_re', 'src_im'});
[nx, ny, nz1] = size(S.poro);
dx = S.dx;
mgrid = set_grid(0, 0, dx, nx * dx, dx, ny * dx, dx, (nz1 - 1) * dx);
assert(mgrid.num_x == nx && mgrid.num_y == ny && mgrid.num_z == nz1 - 1, 'grid size mismatch');
omegac = 2 * pi * S.freq;
lambda = S.c(1) / S.freq;
opts = {'NRL'};
if S.correction
    opts{end + 1} = 'correction';
end

% non-reflecting layer at the lateral edges: the toolbox example values (gamma 0.5, alpha 0.1 at dx = lambda/8),
% with alpha scaled so that the layer has the same thickness in wavelengths on every grid
NRL_gamma = 0.5;
NRL_alpha = 0.1 * dx / (lambda / 8);

P = double(S.poro);
med = struct('c0', S.c(1), 'rho0', S.rho(1), 'cb', S.cb, 'NRL_gamma', NRL_gamma, 'NRL_alpha', NRL_alpha);
med.c = S.c(1) * P + S.c(2) * (1 - P);
med.rho = S.rho(1) * P + S.rho(2) * (1 - P);
med.ca = S.ca(1) * P + S.ca(2) * (1 - P);
med.beta = 0 * P;
clear P
fprintf('mSOUND FSMDM: grid %d x %d x %d (%.1f M cells), dx %.3f mm (lambda/%.2f), reflection order %d, opts %s\n', ...
        nx, ny, nz1, nx * ny * nz1 / 1e6, dx * 1e3, lambda / dx, S.reflection_order, strjoin(opts, ' '));

t = tic;
Pf = Forward3D_fund(mgrid, med, S.src, omegac, S.reflection_order, opts{:});
t_head = toc(t);
p_head = single(abs(Pf) / sqrt(2));
clear Pf med
fprintf('head: %.1f s, peak %.4g\n', t_head, max(p_head(:)));

p_water = [];
t_water = NaN;
if S.run_water
    medw = struct('c0', S.c(1), 'rho0', S.rho(1), 'cb', S.cb, 'NRL_gamma', NRL_gamma, 'NRL_alpha', NRL_alpha, ...
                  'c', S.c(1), 'rho', S.rho(1), 'ca', S.ca(1), 'beta', 0);
    t = tic;
    Pw = Forward3D_fund(mgrid, medw, S.src, omegac, 0, opts{:});
    t_water = toc(t);
    p_water = single(abs(Pw) / sqrt(2));
    clear Pw
    fprintf('water: %.1f s, peak %.4g; head / water %.4f\n', t_water, max(p_water(:)), max(p_head(:)) / max(p_water(:)));
end
reflection_order = S.reflection_order; correction = S.correction; %#ok<NASGU>
save(fout, 'p_head', 'p_water', 't_head', 't_water', 'NRL_gamma', 'NRL_alpha', 'reflection_order', 'correction', ...
     '-v7.3');
end
