function [Q, dQdU] = qfield(u, dx1, dx2, dx3)
    % Q = qfield(u, dx1, dx2, dx3)
    % evaluate Q(x) given u_i(x) where
    %            du_i   du_j
    %   Q(x) = - ---- x ----
    %            dx_j   dx_i
    % and the sensitivity coefficient matrix
    %   dQ(x_i) / dU(x_j)
    %
    % Input:
    %   u   (:,:,:,3)   velocity field
    %   dx1 (1,1)       grid spacing in x1 direction
    %   dx2 (1,1)       grid spacing in x2 direction
    %   dx3 (1,1)       grid spacing in x3 direction
    % Output:
    %   Q       (Nx,Ny,Nz)  Q field
    %   dQdU    (Nx*Ny*Nx,Nx*Ny*Nz*3) sparse array
    % 
    % velocity gradients are evaluated using second order central finite
    % differences. the velocity must be sampled on a uniform grid
    arguments
        u           (:,:,:,3)
        dx1         (1,1)
        dx2         (1,1)
        dx3         (1,1)
    end
    
    n_grid          = size(u, 1:3);
    n_elements      = prod(n_grid);

    %% evaluate gradients directly with second order central differences
    kernel_x        = reshape(-[-1 0 1]/(2*dx1), [3 1 1]);
    kernel_y        = reshape(-[-1 0 1]/(2*dx2), [1 3 1]);
    kernel_z        = reshape(-[-1 0 1]/(2*dx3), [1 1 3]);
    A11             = convn(u(:,:,:,1), kernel_x, 'same');
    A21             = convn(u(:,:,:,2), kernel_x, 'same');
    A31             = convn(u(:,:,:,3), kernel_x, 'same');
    A12             = convn(u(:,:,:,1), kernel_y, 'same');
    A22             = convn(u(:,:,:,2), kernel_y, 'same');
    A32             = convn(u(:,:,:,3), kernel_y, 'same');
    A13             = convn(u(:,:,:,1), kernel_z, 'same');
    A23             = convn(u(:,:,:,2), kernel_z, 'same');
    A33             = convn(u(:,:,:,3), kernel_z, 'same');
    % apply forward and backward differences at edge points
    A11([1 end],:,:)= (u([2 end],:,:,1) - u([1 end-1],:,:,1))/dx1;
    A21([1 end],:,:)= (u([2 end],:,:,2) - u([1 end-1],:,:,2))/dx1;
    A31([1 end],:,:)= (u([2 end],:,:,3) - u([1 end-1],:,:,3))/dx1;
    A12(:,[1 end],:)= (u(:,[2 end],:,1) - u(:,[1 end-1],:,1))/dx2;
    A22(:,[1 end],:)= (u(:,[2 end],:,2) - u(:,[1 end-1],:,2))/dx2;
    A32(:,[1 end],:)= (u(:,[2 end],:,3) - u(:,[1 end-1],:,3))/dx2;
    A13(:,:,[1 end])= (u(:,:,[2 end],1) - u(:,:,[1 end-1],1))/dx3;
    A23(:,:,[1 end])= (u(:,:,[2 end],2) - u(:,:,[1 end-1],2))/dx3;
    A33(:,:,[1 end])= (u(:,:,[2 end],3) - u(:,:,[1 end-1],3))/dx3;

    %% evaluate Q field
    Q               =-(A11.*A11 + A22.*A22 + A33.*A33 ...
                    + 2*A12.*A21 + 2*A13.*A31 + 2*A23.*A32);

    if nargout < 2
        return;
    end

    %% formulate differential operator in x direction
    [imat,jmat,kmat]= ndgrid(2:n_grid(1)-1, 1:n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat  , jmat, kmat);
    xp              = sub2ind(n_grid, imat+1, jmat, kmat);
    xm              = sub2ind(n_grid, imat-1, jmat, kmat);
    I               = ones(numel(x0),1);
    Dx              = sparse([x0(:) x0(:)], [xp(:) xm(:)], [+I(:) -I(:)]/(2*dx1), n_elements, n_elements);
    % forward differences at first element
    [imat,jmat,kmat]= ndgrid(1, 1:n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat  , jmat, kmat);
    xp              = sub2ind(n_grid, imat+1, jmat, kmat);
    I               = ones(numel(x0),1);
    Dx              = Dx + sparse([x0(:) x0(:)], [x0(:) xp(:)], [-I(:) +I(:)]/dx1,n_elements, n_elements);
    % backward differences at last element
    [imat,jmat,kmat]= ndgrid(n_grid(1), 1:n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat  , jmat, kmat);
    xm              = sub2ind(n_grid, imat-1, jmat, kmat);
    I               = ones(numel(x0),1);
    Dx              = Dx + sparse([x0(:) x0(:)], [xm(:) x0(:)], [-I(:) +I(:)]/dx1,n_elements, n_elements);

    %% formulate differential operator in y direction
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 2:n_grid(2)-1, 1:n_grid(3));
    x0              = sub2ind(n_grid, imat, jmat  , kmat);
    xp              = sub2ind(n_grid, imat, jmat+1, kmat);
    xm              = sub2ind(n_grid, imat, jmat-1, kmat);
    I               = ones(numel(x0),1);
    Dy              = sparse([x0(:) x0(:)], [xp(:) xm(:)], [+I(:) -I(:)]/(2*dx2), n_elements, n_elements);
    % forward differences at first element
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1, 1:n_grid(3));
    x0              = sub2ind(n_grid, imat, jmat  , kmat);
    xp              = sub2ind(n_grid, imat, jmat+1, kmat);
    I               = ones(numel(x0),1);
    Dy              = Dy + sparse([x0(:) x0(:)], [x0(:) xp(:)], [-I(:) +I(:)]/dx2,n_elements, n_elements);
    % backward differences at last element
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), n_grid(2), 1:n_grid(3));
    x0              = sub2ind(n_grid, imat, jmat  , kmat);
    xm              = sub2ind(n_grid, imat, jmat-1, kmat);
    I               = ones(numel(x0),1);
    Dy              = Dy + sparse([x0(:) x0(:)], [xm(:) x0(:)], [-I(:) +I(:)]/dx2,n_elements, n_elements);

    %% formulate differential operator in z direction
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1:n_grid(2), 2:n_grid(3)-1);
    x0              = sub2ind(n_grid, imat, jmat, kmat  );
    xp              = sub2ind(n_grid, imat, jmat, kmat+1);
    xm              = sub2ind(n_grid, imat, jmat, kmat-1);
    I               = ones(numel(x0),1);
    Dz              = sparse([x0(:) x0(:)], [xp(:) xm(:)], [+I(:) -I(:)]/(2*dx3), n_elements, n_elements);
    % forward differences at first element
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1:n_grid(2), 1);
    x0              = sub2ind(n_grid, imat, jmat, kmat  );
    xp              = sub2ind(n_grid, imat, jmat, kmat+1);
    I               = ones(numel(x0),1);
    Dz              = Dz + sparse([x0(:) x0(:)], [x0(:) xp(:)], [-I(:) +I(:)]/dx3,n_elements, n_elements);
    % backward differences at last element
    [imat,jmat,kmat]= ndgrid(1:n_grid(1), 1:n_grid(2), n_grid(3));
    x0              = sub2ind(n_grid, imat, jmat, kmat  );
    xm              = sub2ind(n_grid, imat, jmat, kmat-1);
    I               = ones(numel(x0),1);
    Dz              = Dz + sparse([x0(:) x0(:)], [xm(:) x0(:)], [-I(:) +I(:)]/dx3,n_elements, n_elements);

    %% formulate sensitivity
    %Q               = A11.*A11 + A22.*A22 + A33.*A33 ...
    %                + 2*A12.*A21 + 2*A13.*A31 + 2*A23.*A32;
    todiag          = @(A) sparse(1:n_elements, 1:n_elements, A(:), n_elements, n_elements);
    A11             = todiag(A11);
    A12             = todiag(A12);
    A13             = todiag(A13);
    A21             = todiag(A21);
    A22             = todiag(A22);
    A23             = todiag(A23);
    A31             = todiag(A31);
    A32             = todiag(A32);
    A33             = todiag(A33);
    dQdU1           = -2*A11*Dx + -2*A21*Dy + -2*A31*Dz;
    dQdU2           = -2*A12*Dx + -2*A22*Dy + -2*A32*Dz;
    dQdU3           = -2*A13*Dx + -2*A23*Dy + -2*A33*Dz;
    dQdU            = cat(2, dQdU1, dQdU2, dQdU3);
end