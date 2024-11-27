function [f, gradf, p_field, vel_NSE, acc_NSE] = INSEresidual(x1, x2, x3, u_mean, u_var, u_prime, p_BC, pos, vel, acc, nu, gamma)
    % [f, gradf] = INSEresidual(x1, x2, x3, u_field, p_BC, pos, acc, u_mean, u_std, nu)
    %
    % evaluate objective function and its gradient for Kriging with Navier-Stokes dynamics
    %
    % the objective function f comprises two terms:
    %   a physics-penalty, which measures the distance between observations
    %   of fluid acceleration and the predicted acceleration under NS
    %   dynamics and
    %   a statistical penalty, which measures the deviation of the proposed
    %   solution from the prior Kriging estimate
    arguments
        x1      (1,:)       % x1 coordinate of solution, including domain boundary
        x2      (1,:)       % x2 coordinate
        x3      (1,:)       % x3 coordinate
        u_mean  (:,:,:,3)   % central estimate of the velocity field
        u_var   (:,:,:,3)   % uncertainty in estimate of velocity field
        u_prime (:,:,:,3)   % velocity field
        p_BC    (:,1)       % pressure information, sampled on the solution boundary 
        pos     (3,:)       % position of control points
        vel     (3,:)       % velocity at control points
        acc     (3,:)       % acceleration at control points
        nu      (1,1)       % kinematic viscosity
        gamma   (1,1)       % physics loss weight
    end
    n_grid  = size(u_mean, 1:3);
    n_elem  = prod(n_grid);
    n_BC    = length(p_BC);
    n_pts   = size(pos,2);
    assert(length(x1) == n_grid(1), 'expected x1 to be same size as u_field(:,1,1,1)')
    assert(length(x2) == n_grid(2), 'expected x2 to be same size as u_field(1,:,1,1)')
    assert(length(x3) == n_grid(3), 'expected x3 to be same size as u_field(1,1,:,1)')
    assert(isequal(size(u_prime), size(u_mean)), 'expected u_mean to be same size as u_field')
    assert(isequal(size(u_prime), size(u_var )), 'expected u_std to be same size as u_field')
    tic;

    %% grid
    dx1     = mean(diff(x1));
    dx2     = mean(diff(x2));
    dx3     = mean(diff(x3));
    interior= true(n_grid);
    interior([1 end],:,:) = false;
    interior(:,[1 end],:) = false;
    interior(:,:,[1 end]) = false;
    boundary= ~interior;
    n_interior  = nnz(interior);
    
    %% project perturbation onto solenoidal field
    u_prime = project_solenoidal(u_prime, dx1, dx2, dx3);
    u_field = u_mean + u_prime;
    
    %% solve for pressure field
    [Q,dQdU]    = qfield(u_field, dx1, dx2, dx3);
    PandQ       = Q;        % source term
    PandQ(boundary) = p_BC; % introduce boundary condition on grid
    p_field     = poisson3d(PandQ, dx1, dx2, dx3);
    %[p_field,Q,L,dQdU]=INSEpressure(u_field,p_BC,dx1,dx2,dx3);
    
    %% evaluate acceleration due to pressure
    [Dx,Dy,Dz,SPL]  = grad_operator_M1Q4(x1, x2, x3, pos);
    acc_pressure    = [-Dx*p_field(:); -Dy*p_field(:); -Dz*p_field(:)];
    
    %% solve for the viscous acceleration
    Dxx     = nu * del_operator_M1Q4(x1, x2, x3, pos);
    u1      = u_field(:,:,:,1);
    u2      = u_field(:,:,:,2);
    u3      = u_field(:,:,:,3);
    % interpolate velocity
    vel_NSE = [SPL*u1(:); SPL*u2(:); SPL*u3(:)];
    % acceleration due to viscosity
    acc_visc= [Dxx*u1(:); Dxx*u2(:); Dxx*u3(:)]; 

    %% evaluate residual for Navier-Stokes dynamics
    acc_NSE     = acc_pressure + acc_visc;
    acc_res     = acc_NSE - [acc(1,:), acc(2,:), acc(3,:)]';
    vel_res     = vel_NSE - [vel(1,:), vel(2,:), vel(3,:)]';
    
    % objective funtion
    f_vel       = sum(vel_res.^2, 'all');
    f_nse       = sum(acc_res.^2, 'all');
    f_stat      = sum(u_prime.^2./u_var, 'all');
    % combine physics loss and surprise loss
    f           = f_stat + f_nse*gamma;
    
    if nargout < 2
        return;
    end
    
    %% gradient of objective function 
    % gradient of objective function with respect to pressure field
    grad_p      = (2*acc_res(:)' * [-Dx; -Dy; -Dz]); 
    % gradient of objective with respect to boundary condition and source term
    grad_p      = reshape(grad_p, n_grid);
    grad_pandq  = poisson3d_adjoint(grad_p, dx1, dx2, dx3);
    % gradient of objective with respect to nonlinear pressure term
    grad_NL     = grad_pandq( interior)' * dQdU(interior,:);
    % gradient of objective with respect to pressure boundary condition
    grad_p_BC   = grad_pandq(~interior)';
    % gradient of objective with respect to viscous term
    grad_visc   = 2*acc_res(:)' * blkdiag(Dxx,Dxx,Dxx);
    
    % combine contributions of nonlinear pressure and velocity
    grad_u      = grad_visc + grad_NL;
    grad_nse    = [grad_u(:); grad_p_BC(:)];

    % loss function for statistical deviation
    grad_stat   = 2*u_prime ./ u_var.^2;
    % no loss associated with pressure boundary condition
    grad_stat   = [grad_stat(:); zeros(n_BC,1)];

    %% combine loss functions
    gradf       = grad_stat + grad_nse*gamma;

    %% project grad onto solenoidal
    gradf_u     = reshape(gradf(1:3*n_elem), [n_grid 3]);
    gradf_u     = project_solenoidal(gradf_u, dx1, dx2, dx3);
    gradf(1:3*n_elem) = gradf_u(:);
    toc;
    
    %% reshape 
    n_part      = size(pos,2);
    vel_NSE     = reshape(vel_NSE, n_part, 3)';  % updated velocity sampled on tracers
    acc_NSE     = reshape(acc_NSE, n_part, 3)';  % updated acceleration sampled on tracers
end

