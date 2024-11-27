function p = poisson3d(PandQ, dx1, dx2, dx3)
    % Solve poisson equation
    %   del2(p) = Q
    % using discrete sine transform
    %
    % The Laplace operator is discretised using the standard, second order 7 point stencil
    % The source term is defined on the interior of the domain
    %   Q(2:end-1,2:end-1,2:end)
    % The exterior of the domain defines the boundary condition, i.e.
    %   p([1 end],:,:) = Q([1 end], :, :);
    %   p(:,[1 end],:) = Q(:, [1 end], :);
    %   p(:,:,[1 end]) = Q(:, :, [1 end]);
    % Input:
    %   Q       (:,:,:) source term and boundary condition
    %   dx1     (1,1)   grid spacing in first dimension
    %   dx2     (1,1)   grid spacing in second dimension
    %   dx3     (1,1)   grid spacing in third dimension
    % Output:
    %   p       (:,:,:) solution
    arguments
        PandQ   (:,:,:) % source term and boundary condition
        dx1     (1,1)   % grid spacing in x1 dimension
        dx2     (1,1)   % x2 spacing
        dx3     (1,1)   % x3 spacing
    end
    
    %% define grid
    n_grid      = size(PandQ);
    assert(all(n_grid>=3), 'grid size must be at least 3');
    
    %% correct the source term for Dirichlet BCs
    Q               = PandQ(2:end-1,2:end-1,2:end-1); % 
    Q([1 end],:,:)  = Q([1 end],:,:) - PandQ([1 end],2:end-1,2:end-1)/dx1^2;
    Q(:,[1 end],:)  = Q(:,[1 end],:) - PandQ(2:end-1,[1 end],2:end-1)/dx2^2;
    Q(:,:,[1 end])  = Q(:,:,[1 end]) - PandQ(2:end-1,2:end-1,[1 end])/dx3^2;
    
    %% compute discrete sine transform
    % perform odd extension
    Q       = cat(1, zeros([1,size(Q,2),size(Q,3)]), Q, zeros([1,size(Q,2),size(Q,3)]), -flip(Q,1)); % odd extension in x1 direction
    Q       = cat(2, zeros([size(Q,1),1,size(Q,3)]), Q, zeros([size(Q,1),1,size(Q,3)]), -flip(Q,2)); % odd extension in x2 direction
    Q       = cat(3, zeros([size(Q,1),size(Q,2),1]), Q, zeros([size(Q,1),size(Q,2),1]), -flip(Q,3)); % odd extension in x3 direction
    n_ext   = size(Q);% size of extended domain
    % evaluate transform
    Qhat    = fftn(Q);
    Qhat    = 1i*imag(Qhat);
    
    %% formulate discrete Laplacian operator
    omega1  = reshape(2*pi/n_ext(1) * (0 : n_ext(1)-1), [n_ext(1) 1 1]);
    omega2  = reshape(2*pi/n_ext(2) * (0 : n_ext(2)-1), [1 n_ext(2) 1]);
    omega3  = reshape(2*pi/n_ext(3) * (0 : n_ext(3)-1), [1 1 n_ext(3)]);
    mu      = -4*(sin(omega1/2).^2/dx1^2 + sin(omega2/2).^2/dx2^2 + sin(omega3/2).^2/dx3^2);
    mu(1,1) = 1;   % avoid dividing by zero, Qhat(1,1)=0 anyway
    p	    = ifftn(Qhat./mu, [], 'symmetric');
    p       = p(1:n_grid(1),1:n_grid(2),1:n_grid(3)); % Extract p(i,j) from its odd extension
    
    %% assign boundary condition at edge
    p([1 end],:,:) = PandQ([1 end], :, :);
    p(:,[1 end],:) = PandQ(:, [1 end], :);
    p(:,:,[1 end]) = PandQ(:, :, [1 end]);
end