function Rxx_phys = projectResolvent(obj, ngrid, niter, nufun, pgtol)
    % projectResolvent(...)
    %
    % projecect two-point correlation function 
    % onto two point correlation function obtained from resolvent analysis
    %
    % Input:
    %   niter       (1,1)   number of iterations used
    arguments
        obj         (1,1)   GPChannelFlowCorrelation
        ngrid       (1,1)   double % number of points for discretisation
        niter       (1,1)   {mustBeInteger,mustBeNonnegative}
        nufun       (1,1)   function_handle = @(z,k) ones(size(z)); % eddy viscosity profile
        pgtol       (1,1)   = 1e-6
    end
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% evaluate spline basis at grid collocation points
    B0x1_grid       = obj.splinebasis(obj.x1vec, 0); % zeroth derivative (interpolant) at grid points
    B1x1_grid       = obj.splinebasis(obj.x1vec, 1); % first derivative at grid points
    % full spline basis
    Phi             = blkdiag(B0x1_grid, B0x1_grid, B0x1_grid);
    Phi_inv         = full(inv(Phi));

    % integrate over knot points to formulate continuity constraint
    B1_int          = B0x1_grid(2:end,:) - B0x1_grid(1:end-1,:);
    B0_int          = zeros(obj.n_x(1)-1, obj.n_basis(1));
    for m = 1 : obj.n_x(1)-1
        xfine       = linspace(obj.x1vec(m), obj.x1vec(m+1), 21);
        Bfine       = obj.splinebasis(xfine, 0);
        B0_int(m,:) = trapz(xfine, Bfine, 1);
    end

    %% evaluate spline/Fourier model on cartesian grid
    % evaluate inner product with spline
    Rxx_four       = obj.Rij_four;
    Rxx_four       = reshape(Rxx_four, [3*n_spline 3*n_spline n_k2 n_k3]);
    Rxx_four       = pagemtimes(full(Phi), pagemtimes(Rxx_four, full(Phi')));

    %% find dissipation rate profile from existing model
    % mixed spline/fourier coefficients 
    H_four          = reshape(obj.Rij_four, [3*n_spline 3*n_spline n_k2 n_k3]);
    % spline coefficients evaluated at r=0, for different derivatives
    Dx2             = reshape(1i*obj.k2vec, [1 1 n_k2 1]);
    Dx3             = reshape(1i*obj.k3vec, [1 1 1 n_k3]);
    H0_phys         = real(mean(H_four, [3 4]));%ifft(ifft(H_four, [], 4), [], 3, 'symmetric');
    H0_phys_dx2     = real(mean(H_four .* conj(Dx2), [3 4]));
    H0_phys_dx3     = real(mean(H_four .* conj(Dx3), [3 4]));
    H0_phys_dx2dx2  = real(mean(H_four .* Dx2 .* conj(Dx2), [3 4]));
    H0_phys_dx3dx3  = real(mean(H_four .* Dx3 .* conj(Dx3), [3 4]));
    % not sure why, but sign flipped?
    H0_phys_dx2dx3  =-real(mean(H_four .* Dx2 .* conj(Dx3), [3 4]));
    % gradient operator
    Dx1             = obj.splinebasis(obj.x1vec, 1);
    Dx1             = blkdiag(Dx1, Dx1, Dx1);
    Rxx_0           = Phi * H0_phys * Phi';
    Rxx_dx1dx1      = Dx1 * H0_phys * Dx1';
    Rxx_dx2dx2      = Phi * H0_phys_dx2dx2 * Phi';
    Rxx_dx3dx3      = Phi * H0_phys_dx3dx3 * Phi';
    % select particular components
    Lu1             = [eye(n_spline), zeros(n_spline), zeros(n_spline)];
    Lu2             = [zeros(n_spline), eye(n_spline), zeros(n_spline)];
    Lu3             = [zeros(n_spline), zeros(n_spline), eye(n_spline)];
    % TKE profile
    tke_profile     = 1/2*diag(Lu1*Rxx_0*Lu1' + Lu2*Rxx_0*Lu2' + Lu3*Rxx_0*Lu3');
    R12_profile     = diag(Lu1 * Rxx_0 * Lu2');
    % energy dissipation profile
    R11_dx1dx1      = diag(Lu1 * Rxx_dx1dx1 * Lu1'); % (du/dx)^2
    R22_dx1dx1      = diag(Lu2 * Rxx_dx1dx1 * Lu2'); % (dv/dx)^2
    R33_dx1dx1      = diag(Lu3 * Rxx_dx1dx1 * Lu3'); % (dw/dx)^2
    R11_dx2dx2      = diag(Lu1 * Rxx_dx2dx2 * Lu1'); % (du/dx)^2
    R22_dx2dx2      = diag(Lu2 * Rxx_dx2dx2 * Lu2'); % (dv/dx)^2
    R33_dx2dx2      = diag(Lu3 * Rxx_dx2dx2 * Lu3'); % (dw/dx)^2
    R11_dx3dx3      = diag(Lu1 * Rxx_dx3dx3 * Lu1'); % (du/dx)^2
    R22_dx3dx3      = diag(Lu2 * Rxx_dx3dx3 * Lu2'); % (dv/dx)^2
    R33_dx3dx3      = diag(Lu3 * Rxx_dx3dx3 * Lu3'); % (dw/dx)^2
    
    eps_profile     = (R11_dx1dx1 + R22_dx1dx1 + R33_dx1dx1 ...
                     + R11_dx2dx2 + R22_dx2dx2 + R33_dx2dx2 ...
                     + R11_dx3dx3 + R22_dx3dx3 + R33_dx3dx3) * obj.nu;
    % eddy viscosity profile from k-epsilon model
    C_mu            = 0.09; % eddy viscosity constant
    nu_T_profile    = obj.nu + C_mu*tke_profile.^2 ./ eps_profile;

    %% reynolds stress profile
    utau=6.3980e-2;
    [~,Ubar]=obj.reynolds([1;0;0]*obj.x1vec,[0;0;0]*obj.x1vec);
    dUdy = gradient(Ubar(2,:), obj.x1vec);
    nu_T_fun = nufun(obj.x1vec) * obj.nu;
    tau_profile=-R12_profile + dUdy(:).*obj.nu;
    nu_T_profile = utau^2 * (-obj.x1vec(:)) ./ dUdy(:);

    figure(98);
    clf;
    plot(obj.x1vec, tau_profile/utau^2, 'k-', 'DisplayName', '$-\overline{u_1u_2} + \nu\mathrm{d}U/\mathrm{d}y$');
    hold on;
    plot(obj.x1vec, dUdy(:) .* nu_T_profile(:) / utau^2, 'DisplayName', '$k-\epsilon$')
    plot(obj.x1vec, dUdy(:) .* nu_T_fun(:) / utau^2, 'DisplayName', 'Cess')
    
    set(gca,'fontsize',20,'TickLabelInterpreter','latex')
    set(legend,'interpreter','latex')
    xlabel('$x_2/h$','interpreter','latex')
    ylabel('$\tau^+$','interpreter','latex')
    
    %% eddy viscosity profile
    figure(99);
    clf;
    plot(obj.x1vec, nu_T_profile/obj.nu, 'k-', 'DisplayName', '$k-\epsilon$');
    hold on;
    plot(obj.x1vec, nu_T_fun/obj.nu, 'k--', 'DisplayName', '$\nu_T(x)$');
    ylim([0 20])
    %% dissipation rate profile
    figure(100);
    h=1;
    Ubulk=trapz(obj.x1vec,Ubar(2,:))/h;
    eps_plus   = utau^2/h*Ubulk; %utau^4/obj.nu;
    dudx_plus  = (utau/h);% (utau^2/obj.nu);
    clf;
    plot(obj.x1vec, eps_profile/eps_plus, 'k-', 'DisplayName', '$\epsilon/\nu$');
    hold on;
    % gradients in wall normal direction du1/dx1 etc.
    plot(obj.x1vec, R11_dx1dx1/dudx_plus^2, 'ro-', 'DisplayName', '$\partial_1 u_1^2$');
    plot(obj.x1vec, R22_dx1dx1/dudx_plus^2, 'rs-', 'DisplayName', '$\partial_1 u_2^2$');
    plot(obj.x1vec, R33_dx1dx1/dudx_plus^2, 'rd-', 'DisplayName', '$\partial_1 u_3^2$');
    % streamwise gradients du1/dx2 etc
    plot(obj.x1vec, R11_dx2dx2/dudx_plus^2, 'go-', 'DisplayName', '$\partial_2 u_1^2$');
    plot(obj.x1vec, R22_dx2dx2/dudx_plus^2, 'gs-', 'DisplayName', '$\partial_2 u_2^2$');
    plot(obj.x1vec, R33_dx2dx2/dudx_plus^2, 'gd-', 'DisplayName', '$\partial_2 u_3^2$');
    % spanwise gradients du1/dx3 etc.
    plot(obj.x1vec, R11_dx3dx3/dudx_plus^2, 'bo-', 'DisplayName', '$\partial_3 u_1^2$');
    plot(obj.x1vec, R22_dx3dx3/dudx_plus^2, 'bs-', 'DisplayName', '$\partial_3 u_2^2$');
    plot(obj.x1vec, R33_dx3dx3/dudx_plus^2, 'bd-', 'DisplayName', '$\partial_3 u_3^2$');
    ylim([0 0.3]);
    set(gca,'ticklabelinterpreter','latex','fontsize',20);
    xlabel('$y/h$','interpreter','latex','fontsize',20);
    ylabel('$\epsilon h / (u_\tau^2 U_0)$','interpreter','latex','fontsize',20);
    set(legend,'interpreter','latex','fontsize',20,'numcolumns',3)
    set(gca,'yscale','log')
    ylim([1e-3 1e3]);
    %% formulate resolvent modes
    fprintf('formulating resolvent modes...\n');
    Q_proj          = cell(1, 1, n_k2, n_k3);
    ik2m            = knnsearch(obj.k2vec(:), -obj.k2vec(:), 'K', 1);
    ik3m            = knnsearch(obj.k3vec(:), -obj.k3vec(:), 'K', 1);
    Rxx_proj        = Rxx_four; % projection onto resolvent 
    for ik2p = 1 : n_k2
        for ik3p = 1 : ceil(n_k3/2)
            %% evaluate covariance matrix from resolvent
            tic;
            Rxx_k   = obj.OSSQ_lyap(obj.x1vec, obj.k2vec(ik2p), obj.k3vec(ik3p), ngrid, nufun);
            Rxx_k   = conj(Rxx_k);% not sure why... but this seems to be necessary
            % eigenvalue decomposition to get POD modes
            Rxx_k   = 1/2*(Rxx_k+Rxx_k');
            [Q,D]   = eig(Rxx_k);
            [D,order]=sort(diag(D), 'descend');
            Q       = Q(:,order);

            % retain only n_modes
            Q_proj{1,1,ik2p,ik3p} = Q;
            Q_proj{1,1,ik2m(ik2p),ik3m(ik3p)} = conj(Q);
            
            fprintf('k2=%3d, k3=%3d, took %g s\n', ik2p, ik3p, toc);
            
            %% project onto nearest diagonal, definite solution
            d0          = diag(Q' * Rxx_four(:,:,ik2p, ik3p) * Q);
            d0          = max(0, real(d0));
            R_near      = Q*diag(d0)*Q';
            Rxx_proj(:,:,ik2p, ik3p) = R_near;
            Rxx_proj(:,:,ik2m(ik2p),ik3m(ik3p)) = conj(R_near);

            continue;

            %% compare
            figure(10);
            clf;
            tiledlayout(1,3);
            nexttile;
            imagesc(abs(Rxx_four(:,:,ik2p,ik3p)));
            axis equal tight xy;
            colorbar;
            title('original')

            nexttile;
            imagesc(abs(Rxx_k));
            axis equal tight xy;
            colorbar;
            title('resolvent');

            nexttile;
            imagesc(abs(R_near));
            axis equal tight xy;
            colorbar;
            title('projection');
            continue;

            %% compare component by component
            R_resolvent  = reshape(Rxx_k, [obj.n_basis(1) 3 obj.n_basis(1) 3]);
            R_resolvent  = permute(R_resolvent, [1 3 2 4]);
            Rij_fit      = reshape(Rxx_four(:,:,ik2p,ik3p), [obj.n_basis(1) 3 obj.n_basis(1) 3]);
            Rij_fit      = permute(Rij_fit, [1 3 2 4]);
            
            [X1,X1P]=ndgrid(obj.x1vec, obj.x1vec);
            figure(1);
            layout=tiledlayout(3,6,'TileSpacing','compact','Padding','compact');
            for i = [1 2 3]
                for j = [1 2 3]
                    %% resolvent
                    nexttile;
                    H=pcolor(X1, X1P, abs(R_resolvent(:,:,i,j)));
                    set(H,'edgecolor','none','facecolor','interp');
                    axis equal tight;
                    %colorbar;
                    titstr=sprintf('$\\langle \\hat{u}_%d \\hat{u}_%d\\rangle, k_x=%0.1f, k_z=%0.1f$', i, j, obj.k2vec(ik2p), obj.k3vec(ik3p));
                    title(titstr,'interpreter','latex','fontsize',20);
                    xlim([-1 0]);
                    ylim([-1 0]);
                    %% fit
                    nexttile;
                    H=pcolor(X1, X1P, abs(Rij_fit(:,:,i,j)));
                    set(H,'edgecolor','none','facecolor','interp');
                    axis equal tight;
                    %colorbar;
                    titstr=sprintf('Fit $\\langle \\hat{u}_%d \\hat{u}_%d\\rangle$', i, j);
                    title(titstr,'interpreter','latex','fontsize',20);
                    xlim([-1 0]);
                    ylim([-1 0]);
                end
            end

            %% debug plot
            figure(2);
            clf;
            subplot(1,4,1);
            imagesc(abs(Rxx_four(:,:,ik2p,ik3p)));
            axis equal tight;
            colorbar;

            subplot(1,4,2);
            imagesc(abs(R_k_near));
            axis equal tight;
            colorbar;
            
            subplot(1,4,3);
            imagesc(imag(Rxx_four(:,:,ik2p,ik3p)));
            axis equal tight;
            colorbar;

            subplot(1,4,4);
            imagesc(imag(R_k_near));
            axis equal tight;
            colorbar;
        end
    end
    R0              = Rxx_four(:,:,1,1);
    [Q_proj_00,~]   = eig(1/2*(R0+R0'));
    Q_proj{1,1,1,1} = Q_proj_00;
    Rxx_proj(:,:,1,1) = Rxx_four(:,:,1,1);
    Q_proj          = cell2mat(Q_proj);

    %% evaluate solution on Cartesian grid
    % inverse transform
    Rxx_phys        = ifft(ifft(Rxx_proj,[],4),[],3,'symmetric');
    % shift origin to r2vec==0, r3vec==0
    Rxx_phys        = fftshift(fftshift(Rxx_phys,4),3);
    % reshape 
    Rxx_phys        = reshape(Rxx_phys, [n_spline 3 n_spline 3 n_k2 n_k3]);
    % order as n_spline,n_spline,n_k2,n_k3,3,3
    Rxx_phys        = permute(Rxx_phys, [1 3 5 6 2 4]);

    %% find nearest positive-definite solution 
    %{
    % solution satisfies the boundary conditions and continuity
    % solution is nearest to uiuj_covariance in the least-squares
    % sense, weighted by factor of rho(x,x',y,z)
    fprintf('solving with constraints and positive definite condition...\n');
    tic;
    % choose weights in inverse proportion to statistical uncertainty
    rho_x           = repmat(rdf_x_grid(:), [3 1]);% ./ sqrt(abs(grid_variance(:)));
    rho_x           = rho_x / mean(rho_x);
    CtC3B           = CtC3 * B0_xtra3_inv;
    rho_x           = rho_x .* diag(CtC3B)/geomean(abs(eig(CtC3B)));
    % weight rho_x by 1/tke
    %rho_x           = rho_x ./ abs(grid_variance(:));
    rho_xxyz        = reshape(rho_x, [3*n_basis 1 1 1]) ...
                    .*reshape(rho_x, [1 3*n_basis 1 1]) ...
                    .*reshape(rdf_y_grid, [1 1 n_k2 1]) ...
                    .*reshape(rdf_z_grid, [1 1 1 n_k3]);
    rho_xxyz(:,:,1) = sum(rho_xxyz,[3 4]);
    for m = 1 : size(rho_xxyz,1)
        rho_xxyz(m,m,1,1) = sum(rho_xxyz(m,:,1,1), 'all');
        %rho_xxyz(m,m,1,1) = sum(rho_xxyz(m,:,:,:), 'all');
    end
    
    % normalise weighting to unit norm
    %rho_xxyz        = rho_xxyz / norm(rho_xxyz,'fro') * numel(rho_xxyz);
    
    % solve in least squares sense for a positive definite solution
    [~,R_grid] = lsqresolvent(R_grid, Q_proj, rho_xxyz, niter, pgtol);
    fprintf('took %0.1f seconds\n', toc);
    %}
end
