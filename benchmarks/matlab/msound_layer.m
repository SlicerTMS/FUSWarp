function msound_layer(fin, fout)
% Plane wave through a 1D profile with mSOUND (called by benchmarks/msound_layer_test.py).
% fin (HDF5): poro [nz+1] along the march, dx = dz [m], freq, c, rho, ca, cb, correction, nx, kx [1/m].
% fout: p_end = |p| on the last plane for the unit plane wave exp(i kx x) on the first plane.
S = struct();
for k = {'poro', 'dx', 'freq', 'c', 'rho', 'ca', 'cb', 'correction', 'nx', 'kx'}
    S.(k{1}) = h5read(fin, ['/' k{1}]);
end
n = 4;
nx = double(S.nx);
nz1 = numel(S.poro);
mgrid = set_grid(0, 0, S.dx, nx * S.dx, S.dx, n * S.dx, S.dx, (nz1 - 1) * S.dx);
P = repmat(reshape(double(S.poro), 1, 1, nz1), nx, n, 1);
med = struct('c0', S.c(1), 'rho0', S.rho(1), 'cb', S.cb);
med.c = S.c(1) * P + S.c(2) * (1 - P);
med.rho = S.rho(1) * P + S.rho(2) * (1 - P);
med.ca = S.ca(1) * P + S.ca(2) * (1 - P);
med.beta = 0 * P;
opts = {};
if S.correction
    opts = {'correction'};
end
src = exp(1i * S.kx * mgrid.x(:)) * ones(1, n);
Pf = Forward3D_fund(mgrid, med, src, 2 * pi * S.freq, 0, opts{:});
p_end = abs(mean(mean(Pf(:, :, end) .* conj(src))));
h5create(fout, '/p_end', 1);
h5write(fout, '/p_end', p_end);
end
