%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compare gaussian process model to a reference model

addpath([pwd '/../shenfun'])
addpath(genpath([fileparts(mfilename('fullpath')) '/core']));

%% input parameters
src_dir         = 'L:\shenfun\Re180\';
simname         = 'Re180_128_192_192';
src_model_path  = [src_dir '/downsample2x/noise1/360/epoch5/GPModel.mat'];
ref_model_path  = [src_dir '/downsample32x/noise1/360/reference/GPModel500.mat'];

font_size       = 20;
fig_offset      = 200;
nnz_eigs        = 130;

%% start pool
pool            = gcp('nocreate');
if isempty(pool)
    pool        = parpool('Threads');
end

%% get simulation information from particle file
sim_file        = sprintf('%s/%s.h5', src_dir, simname);
fprintf('loading simulation from %s\n', sim_file);
info            = shenfun_read_parameters(sim_file);
flow            = info.flow;

%% load ChannelFlowCorrelation object
fprintf('loading %s\n', src_model_path);
src_model       = load(src_model_path);
src_model       = src_model.correlation;
fprintf('loading reference %s\n', ref_model_path);
ref_model       = load(ref_model_path);
ref_model       = ref_model.correlation;

%% get parameters of model
n_basis         = src_model.n_basis(1);
n_k2            = src_model.n_k2;
n_k3            = src_model.n_k3;
k2vec=src_model.k2vec;
k3vec=src_model.k3vec;

%% build transfer function
%transfer_function= zeros(3*n_basis, 3*n_basis, n_k2, n_k3);
transfer_function= zeros(nnz_eigs, nnz_eigs, n_k2, n_k3);
max_gain=zeros(n_k2,n_k3);
avg_gain=zeros(n_k2,n_k3);

for ik2 = 1 : n_k2
    for ik3 = 1 : n_k3
        H_k     = src_model.Rij_four(:,:,:,:,ik2,ik3);
        H_k0    = ref_model.Rij_four(:,:,:,:,ik2,ik3);
        % reshape to 3*n_basis
        H_k     = reshape(H_k, [3*n_basis 3*n_basis]);
        H_k0    = reshape(H_k0,[3*n_basis 3*n_basis]);
        % ensure Hermitian symmetry
        H_k0    = 1/2*(H_k0+H_k0');
        H_k     = 1/2*(H_k+H_k');

        %{
        % find span of H_k0 - this corresponds to the first nnz_eigs columns
        % of the matrix U in the singular value decomposition U*S*V' = H_k0
        S       = svd(H_k0);
        H_rank  = nnz(S > 1e-6*S(1));
        H_rank  = min(H_rank, nnz_eigs);
        [U0,S0,V0] = svds(H_k0, H_rank);
        % project onto the part of H with only positive eigenvalues
        J_k     = U0' * H_k * U0;
        J_k0    = U0' * H_k0* U0;
        % ensure Hermitian symmetry
        J_k     = 1/2*(J_k + J_k');
        J_k0    = 1/2*(J_k0+J_k0');
        % find cholesky decomp
        L_k     = chol(J_k, 'lower');
        L_k0    = chol(J_k0, 'lower');
        G_k     = L_k/L_k0;
        norm(J_k - G_k*J_k0*G_k','fro')
        % find transfer function between sets of coefficients
        % J = G * J0 * G'
        % U0'*H*U0 = G*U0'*H0*U0*G'
        % 
        %G_k     = transfer(J_k, J_k0);
        %transfer_function(:,:,ik2,ik3)=G_k;
        max_gain(ik2,ik3) = norm(G_k,2);% largest singular value
        avg_gain(ik2,ik3) = mean(diag(G_k));
        %}
        avg_gain(ik2,ik3) = norm(H_k,2)/norm(H_k0,2);%
    end
end

%% evaluate
figure(2);
clf;
imagesc(fftshift(k2vec), fftshift(k3vec), fftshift(avg_gain)');
axis tight square
xlabel('$k_2$');
ylabel('$k_3$');
colorbar;
caxis([0 2]);
colormap redblue;