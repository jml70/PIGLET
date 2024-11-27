%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% test construction of a solenoidal velocity field

%% input parameters
n_grid = [64 64 64];
dx      = 1;
G       = fspecial3('gaussian',7,2);

%% create velocity field
u       = randn([n_grid 3]);
u       = convn(u, G, 'same');
u_pad   = padarray(u, [3 3 3], 'symmetric', 'both');
[ux,uy,uz]=gradient_o6(u_pad, dx, dx, dx);
divu    = ux(:,:,:,1)+uy(:,:,:,2)+uz(:,:,:,3);
divu    = divu(4:end-3,4:end-3,4:end-3);
fprintf('before correction:\n');
fprintf('rms divergence: %g\n', rms(divu(:)*dx));

%% project velocity field
u0      = project_solenoidal(u, dx, dx, dx);
u0_pad  = padarray(u0, [3 3 3], 'symmetric', 'both');
[ux0,uy0,uz0]=gradient_o6(u0_pad, dx, dx, dx);
divu0   = ux0(:,:,:,1) + uy0(:,:,:,2) + uz0(:,:,:,3);
divu0   = divu0(4:end-3,4:end-3,4:end-3);
fprintf('after correction:\n');
fprintf('rms divergence: %g\n', rms(divu0(:)*dx));
