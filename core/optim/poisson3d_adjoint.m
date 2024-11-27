function grad = poisson3d_adjoint(f, dx1, dx2, dx3)
    % dGdQ = poisson3d_adjoint(f, dx1, dx2, dx3)
    %
    % evaluate the gradient dG/dQ of the inner product
    %   G = sum(f .* p, 'all')
    % where the pressure field p is defined
    %   p = poisson3d(Q, dx1, dx2, dx3)
    % 
    % the pressure field is the solution to the poisson equation
    %   del2(p) = Q(2:end-1,2:end-1,2:end-1)
    % the exterior of the domain defines the boundary condition, i.e.
    %   p([1 end],:,:) = Q([1 end], :, :);
    %   p(:,[1 end],:) = Q(:, [1 end], :);
    %   p(:,:,[1 end]) = Q(:, :, [1 end]);
    %
    % Input:
    %   f       (:,:,:) source term and boundary condition
    %   dx1     (1,1)   grid spacing in first dimension
    %   dx2     (1,1)   grid spacing in second dimension
    %   dx3     (1,1)   grid spacing in third dimension
    % Output:
    %   dGdQ    (:,:,:) gradient of objective with respect to Q
    arguments
        f       (:,:,:) % source term and boundary condition
        dx1     (1,1)   % grid spacing in x1 dimension
        dx2     (1,1)   % x2 spacing
        dx3     (1,1)   % x3 spacing
    end
    n_grid      = size(f);
    
    %% evaluate adjoint for source term on interior
    % poisson equation is self adjoint with homogeneous Dirichlet boundary
    % condition p([1 end,:,:) = 0, p(:,[1 end],:) = 0, p(:,:,[1 end]) = 0
    f0          = f;
    f0([1 end],:,:)=0;
    f0(:,[1 end],:)=0;
    f0(:,:,[1 end])=0;
    grad        = poisson3d(f0, dx1, dx2, dx3);
    
    %% correction for Dirichlet boundary conditions
    % Laplace equation solution with inhomogeneous boundary condition maps
    % boundary condition to itself
    % Poisson equation is adjoint to boundary condition correction
    grad0       = grad;
    grad([1 end],:,:) = f([1 end],:,:) - grad0([2 end-1],:,:)/dx1^2;
    grad(:,[1 end],:) = f(:,[1 end],:) - grad0(:,[2 end-1],:)/dx2^2;
    grad(:,:,[1 end]) = f(:,:,[1 end]) - grad0(:,:,[2 end-1])/dx3^2;
    
    %% corners
    grad([1 end],[1 end],[1 end])=f([1 end],[1 end],[1 end]);
end